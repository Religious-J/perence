use super::{
    Action, Format, Job, Operation, Outcome, Server, fail, output::Generation, request::Prepared,
    unavailable,
};
use crate::metrics::{Lease, Request};
use axum::{
    Router,
    body::{Bytes, HttpBody},
    extract::{FromRequest, Request as Incoming},
    http::{HeaderMap, HeaderValue, StatusCode, header::RETRY_AFTER},
    response::Response,
};
use qwen4_server::qwen4_tokenizer::Qwen4Tokenizer;
use serde_json::Value;
use std::{sync::Arc, time::Duration};
use tokio::{sync::mpsc, time::timeout};
use zeroize::{Zeroize, Zeroizing};

/// An admission deadline runs once across upload, tokenization, queueing and
/// slot acquisition. A running generation has no admission timeout.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub(super) max_in_flight: usize,
    pub(super) max_preparing: usize,
    pub(super) request_bytes: usize,
    pub(super) body_budget: u64,
    pub(super) image_budget: u64,
    pub(super) source_pixels: u64,
    pub(super) max_seq_len: usize,
    pub(super) max_output_tokens: usize,
    pub(super) queue_timeout: Duration,
    pub(super) inference_timeout: Option<Duration>,
    pub(super) worker_timeout: Duration,
    pub(super) max_http: usize,
    pub(super) headers: Duration,
    pub(super) write_idle: Duration,
    pub(super) max_websockets: usize,
    pub(super) ws_idle: Duration,
    pub(super) ws_session_bytes: usize,
}

impl Limits {
    pub fn new(max_in_flight: usize, queue_timeout_ms: u64) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=65536).contains(&max_in_flight),
            "max-in-flight must be in 1..=65536"
        );
        anyhow::ensure!(
            (1..=86_400_000).contains(&queue_timeout_ms),
            "queue-timeout-ms must be in 1..=86400000"
        );
        Ok(Self {
            max_in_flight,
            max_preparing: max_in_flight.min(16),
            request_bytes: 64 << 20,
            body_budget: 1 << 30,
            image_budget: 2 << 30,
            source_pixels: crate::resize::DEFAULT_SOURCE_PIXELS,
            max_seq_len: usize::MAX,
            max_output_tokens: usize::MAX,
            max_http: (max_in_flight * 2).clamp(256, 65536),
            headers: Duration::from_secs(30),
            write_idle: Duration::from_secs(30),
            max_websockets: max_in_flight,
            ws_idle: Duration::from_secs(300),
            ws_session_bytes: 64 << 20,
            queue_timeout: Duration::from_millis(queue_timeout_ms),
            inference_timeout: None,
            worker_timeout: Duration::from_secs(120),
        })
    }

    pub(crate) fn for_slots(slots: usize) -> Self {
        Self::new(slots.saturating_mul(5).clamp(1, 65536), 30_000)
            .expect("bounded slot limit and default timeout")
    }

    /// Limit the pages a single request can reserve without narrowing the
    /// shared pool. Only an omitted output budget can use a smaller default.
    pub fn with_token_limits(
        mut self,
        capacity: usize,
        context: usize,
        output: usize,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=capacity).contains(&context),
            "max-seq-len must be positive and at most capacity"
        );
        anyhow::ensure!(
            (1..=context).contains(&output),
            "max-output-tokens must be positive and at most max-seq-len"
        );
        self.max_seq_len = context;
        self.max_output_tokens = output;
        Ok(self)
    }

    /// Bound synchronous work separately from streamed generations. The
    /// source pixel budget covers all frames before resizing a single job.
    pub fn with_input_limits(
        mut self,
        tasks: usize,
        bytes: usize,
        pixels: u64,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=self.max_in_flight.min(256)).contains(&tasks),
            "max-preparing must be positive and at most min(max-in-flight, 256)"
        );
        anyhow::ensure!(
            (1024..=64 << 20).contains(&bytes),
            "max-request-bytes must be in 1024..=67108864"
        );
        anyhow::ensure!(
            (1..=64 << 20).contains(&pixels),
            "max-source-pixels must be in 1..=67108864"
        );
        anyhow::ensure!(
            bytes as u64 <= self.body_budget,
            "max-request-bytes exceeds max-buffered-bytes"
        );
        self.max_preparing = tasks;
        self.request_bytes = bytes;
        self.source_pixels = pixels;
        Ok(self)
    }

    /// Cap raw HTTP inputs while reading, waiting for CPU capacity or
    /// parsing. Other memory (e.g. resized images) has separate bounds.
    pub fn with_body_budget(mut self, limit: u64) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (self.request_bytes as u64..=65536u64 * (64 << 20)).contains(&limit),
            "max-buffered-bytes must cover max-request-bytes and be at most 4 TiB"
        );
        self.body_budget = limit;
        Ok(self)
    }

    /// Aggregate RGB allocations held after preparation. The separate
    /// preparation and source-pixel limits bound transient decoder memory.
    pub fn with_image_budget(mut self, limit: u64) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=4u64 << 40).contains(&limit),
            "max-image-buffer-bytes must be in 1..=4398046511104"
        );
        self.image_budget = limit;
        Ok(self)
    }

    /// Transport deadlines apply before admission and during blocked
    /// socket writes. An active stream has no total response timeout.
    pub fn with_http(
        mut self,
        connections: usize,
        header_ms: u64,
        write_ms: u64,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=65536).contains(&connections),
            "max-http-connections must be in 1..=65536"
        );
        anyhow::ensure!(
            (1..=86_400_000).contains(&header_ms),
            "header-timeout-ms must be in 1..=86400000"
        );
        anyhow::ensure!(
            (1..=86_400_000).contains(&write_ms),
            "write-timeout-ms must be in 1..=86400000"
        );
        self.max_http = connections;
        self.headers = Duration::from_millis(header_ms);
        self.write_idle = Duration::from_millis(write_ms);
        Ok(self)
    }

    pub fn with_websockets(
        mut self,
        connections: usize,
        idle_ms: u64,
        session_bytes: usize,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(connections <= 65536, "max-websockets must be in 0..=65536");
        anyhow::ensure!(
            (1..=86_400_000).contains(&idle_ms),
            "ws-idle-timeout-ms must be in 1..=86400000"
        );
        anyhow::ensure!(
            (1024..=64 << 20).contains(&session_bytes),
            "ws-session-bytes must be in 1024..=67108864"
        );
        self.max_websockets = connections;
        self.ws_idle = Duration::from_millis(idle_ms);
        self.ws_session_bytes = session_bytes;
        Ok(self)
    }

    /// Optional absolute budget from slot admission to the terminal event.
    /// Covers long prefills and generation even when tokens keep arriving.
    pub fn with_inference_timeout(mut self, ms: u64) -> anyhow::Result<Self> {
        anyhow::ensure!(
            ms <= 86_400_000,
            "inference-timeout-ms must be in 0..=86400000"
        );
        self.inference_timeout = (ms > 0).then(|| Duration::from_millis(ms));
        Ok(self)
    }

    pub fn with_worker_timeout(mut self, ms: u64) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=86_400_000).contains(&ms),
            "worker-timeout-ms must be in 1..=86400000"
        );
        self.worker_timeout = Duration::from_millis(ms);
        Ok(self)
    }

    pub fn router(
        self,
        tok: Arc<Qwen4Tokenizer>,
        tx: mpsc::Sender<Job>,
        max_seq_len: usize,
        max_concurrent_slots: usize,
        bind: std::net::IpAddr,
        format: Format,
    ) -> Router {
        super::observed_state(
            tok,
            tx,
            max_seq_len,
            max_concurrent_slots,
            bind,
            format,
            (Arc::default(), self),
        )
        .public_routes(false)
    }
}

pub(super) enum Input {
    Http(Incoming),
    WebSocket(HeaderMap, Value),
}

enum Payload {
    Body {
        headers: HeaderMap,
        body: Bytes,
        _lease: crate::metrics::ByteLease,
    },
    Event(HeaderMap, Value),
}

impl Input {
    async fn read(self, server: &Arc<Server>) -> Result<Payload, Rejection> {
        Ok(match self {
            Self::Http(req) => {
                // Use the HTTP body's trusted bound. Chunked bodies reserve
                // the entire per-request limit before their first read.
                let hint = req.body().size_hint();
                let max = server.limits.request_bytes as u64;
                if hint.lower() > max {
                    return Err(Rejection::Body(StatusCode::PAYLOAD_TOO_LARGE));
                }
                let size = hint.upper().unwrap_or(max).min(max);
                let lease = server
                    .metrics
                    .reserve_body(size, server.limits.body_budget)
                    .ok_or(Rejection::Overloaded)?;
                let headers = req.headers().clone();
                let body = Bytes::from_request(req, server)
                    .await
                    .map_err(|e| Rejection::Body(e.status()))?;
                if body.len() as u64 > size {
                    return Err(Rejection::Body(StatusCode::PAYLOAD_TOO_LARGE));
                }
                Payload::Body {
                    headers,
                    body,
                    _lease: lease,
                }
            }
            Self::WebSocket(headers, body) => Payload::Event(headers, body),
        })
    }
}

impl Drop for Payload {
    fn drop(&mut self) {
        if let Self::Body { body, .. } = self
            && let Ok(mut raw) = std::mem::take(body).try_into_mut()
        {
            raw.as_mut().zeroize();
        }
    }
}

// A realtime generation may combine many frames. Bound the *serialized*
// request during serialization, including chat history and escaped strings.
struct EventBody {
    bytes: Zeroizing<Vec<u8>>,
    limit: usize,
}

impl std::io::Write for EventBody {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.len() > self.limit.saturating_sub(self.bytes.len()) {
            return Err(std::io::Error::other("request body too large"));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Payload {
    fn prepare(
        self,
        s: &Server,
        action: Action,
        task: crate::metrics::Preparation,
    ) -> Result<(Prepared, Generation), Rejection> {
        let mut result = match &self {
            Self::Body { headers, body, .. } => s.prepare(headers, body, action),
            Self::Event(headers, body) => {
                let mut raw = EventBody {
                    bytes: Zeroizing::new(Vec::new()),
                    limit: s.limits.request_bytes,
                };
                serde_json::to_writer(&mut raw, body)
                    .map_err(|e| Rejection::Invalid(e.to_string()))?;
                s.prepare(headers, &raw.bytes, action)
            }
        }
        .map_err(Rejection::Invalid)?;
        let job = &mut result.0.job;
        task.images(&job.images);
        // Charge the job before leaving the bounded CPU pool. The network
        // request may be cancelled while the worker still retains its frames.
        if !job.images.is_empty() {
            let bytes = job
                .images
                .iter()
                .map(|f| f.rgb.as_raw().capacity() as u64)
                .sum();
            let limit = s.limits.image_budget;
            job.image_lease = Some(s.metrics.reserve_images(bytes, limit).ok_or_else(|| {
                if bytes > limit {
                    Rejection::Invalid("decoded image buffer exceeds the per-server budget".into())
                } else {
                    Rejection::Overloaded
                }
            })?);
        }
        Ok(result)
    }
}

pub(super) enum Rejection {
    Unavailable,
    Overloaded,
    Expired,
    Body(StatusCode),
    Invalid(String),
    Preparation,
}

impl Rejection {
    fn outcome(&self) -> Outcome {
        match self {
            Self::Unavailable => Outcome::Unavailable,
            Self::Overloaded => Outcome::Overloaded,
            Self::Expired => Outcome::QueueTimeout,
            Self::Invalid(_) | Self::Body(_) => Outcome::Invalid,
            Self::Preparation => Outcome::Error,
        }
    }

    pub(super) fn message(&self) -> &str {
        match self {
            Self::Unavailable => "inference worker unavailable",
            Self::Overloaded => "inference capacity exhausted",
            Self::Expired => "request queue deadline exceeded",
            Self::Body(StatusCode::PAYLOAD_TOO_LARGE) => "request body too large",
            Self::Body(_) => "could not read request body",
            Self::Invalid(s) => s,
            Self::Preparation => "prompt preparation failed",
        }
    }

    pub(super) fn response(self) -> Response {
        let status = match self {
            Self::Unavailable => return unavailable(),
            Self::Overloaded => StatusCode::TOO_MANY_REQUESTS,
            Self::Expired => StatusCode::SERVICE_UNAVAILABLE,
            Self::Body(code) => code,
            Self::Invalid(_) => StatusCode::BAD_REQUEST,
            Self::Preparation => StatusCode::INTERNAL_SERVER_ERROR,
        };
        let mut reply = fail(status, self.message());
        if matches!(self, Self::Expired | Self::Overloaded) {
            reply
                .headers_mut()
                .insert(RETRY_AFTER, HeaderValue::from_static("1"));
        }
        reply
    }
}

impl Server {
    pub(super) fn live(&self) -> bool {
        !self.tx.is_closed() && self.metrics.progress.busy_for() < self.limits.worker_timeout
    }

    pub(super) fn ready(&self) -> bool {
        !self.metrics.is_draining() && self.live()
    }

    pub(super) fn enter(&self, op: Operation) -> Result<Request, Rejection> {
        if !self.ready() {
            self.metrics.unavailable(op);
            return Err(Rejection::Unavailable);
        }
        let request = self
            .metrics
            .begin(op, self.limits.max_in_flight)
            .map_err(|_| Rejection::Overloaded)?;
        // Recheck after taking the lease so a concurrent drain cannot miss it.
        if !self.ready() {
            request.finish(Outcome::Unavailable);
            return Err(Rejection::Unavailable);
        }
        Ok(request)
    }

    pub(super) async fn admit(
        self: &Arc<Self>,
        op: Operation,
        input: Input,
    ) -> Result<(Generation, Request, usize), Rejection> {
        let request = self.enter(op)?;
        let result = timeout(
            self.limits.queue_timeout,
            self.enqueue_input(op, input, request.lease.clone()),
        )
        .await
        .unwrap_or(Err(Rejection::Expired));
        match result {
            Ok((output, len)) => Ok((output, request, len)),
            Err(failure) => {
                request.finish(failure.outcome());
                Err(failure)
            }
        }
    }

    async fn enqueue_input(
        self: &Arc<Self>,
        op: Operation,
        input: Input,
        lease: Arc<Lease>,
    ) -> Result<(Generation, usize), Rejection> {
        let prewarm = matches!(op, Operation::Prewarm);
        let typing = prewarm && matches!(input, Input::WebSocket(..));
        let action = if prewarm {
            Action::Prewarm
        } else {
            Action::Generate
        };
        let data = input.read(self).await?;
        // Drafts from live typing are opportunistic. Never queue one behind a
        // real generation. Reserve before launching a potentially costly task.
        let permit = if typing {
            self.tx.try_reserve().map_err(|e| match e {
                mpsc::error::TrySendError::Closed(_) => Rejection::Unavailable,
                mpsc::error::TrySendError::Full(_) => Rejection::Overloaded,
            })?
        } else {
            self.tx
                .reserve()
                .await
                .map_err(|_| Rejection::Unavailable)?
        };
        // Do not submit unlimited tokenizer or image work to Tokio. The
        // permit follows the blocking task even if its requester disconnects.
        let queue = self.metrics.wait_for_preparation();
        let pool = self.preparing.clone();
        let cpu = if typing {
            pool.try_acquire_owned()
                .map_err(|_| Rejection::Overloaded)?
        } else {
            pool.acquire_owned()
                .await
                .map_err(|_| Rejection::Unavailable)?
        };
        drop(queue);
        let state = self.clone();
        let task = lease.preparing();
        let (mut prepared, mut output) = tokio::task::spawn_blocking(move || {
            let _permit = cpu;
            data.prepare(&state, action, task)
        })
        .await
        .map_err(|_| Rejection::Preparation)??;
        let job = &mut prepared.job;
        if prewarm && !job.cache_write {
            return Err(Rejection::Invalid("prewarm requires cache writes".into()));
        }
        if typing {
            let end = self.tok.im_end_id().ok_or(Rejection::Preparation)?;
            let n = job
                .tokens
                .iter()
                .rposition(|&v| v == end)
                .ok_or(Rejection::Preparation)?;
            job.tokens[n..].zeroize();
            job.tokens.truncate(n);
        }
        let len = job.tokens.len();
        self.submit(permit, prepared);
        // A closed sender is handled by the normal response consumer. Do
        // not lose a queued error or consume the SSE Cached header here.
        let _ = output
            .rx
            .status
            .wait_for(|s| !matches!(s, super::Progress::Queued))
            .await;
        Ok((output, len))
    }
}
