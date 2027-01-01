use crate::metrics::{Metrics, Operation, Outcome};
use crate::weights::Format;
use std::time::Duration;

use qwen4_server::{
    json_grammar::JsonGrammarState, qwen4_chat::ThinkingBudget, qwen4_sampler::SamplingParams,
};
use tokio::sync::{mpsc, watch};
use zeroize::Zeroize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Generate,
    Prewarm,
    Delete,
}

pub struct Job {
    pub action: Action,
    pub tokens: Vec<i32>,
    pub sampling: SamplingParams,
    pub max_tokens: usize,
    pub grammar: Option<JsonGrammarState>,
    pub scope: Option<String>,
    pub ttl: Option<Duration>,
    pub cache_write: bool,
    pub thinking: Option<ThinkingBudget>,
    pub thinking_open: bool,
    pub images: Vec<crate::resize::Frame>,
    image_lease: Option<crate::metrics::ByteLease>,
    pub visual: Option<[u8; 32]>,
    pub response: Replies,
}

impl Job {
    // The final sampled token is returned to the client without a KV write.
    pub(crate) fn fits_context(&self, capacity: usize) -> bool {
        !self.tokens.is_empty()
            && self
                .tokens
                .len()
                .saturating_add(self.max_tokens.saturating_sub(1))
                <= capacity
    }

    pub fn clear_images(&mut self) {
        self.images.clear();
        self.image_lease = None;
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.tokens.zeroize();
        self.clear_images();
        self.scope.zeroize();
        self.visual.zeroize();
        self.sampling.logit_bias.zeroize();
        self.sampling.seed.zeroize();
    }
}

#[derive(Debug)]
pub enum Event {
    Cached(usize),
    Token(i32),
    Stats {
        drafted: usize,
        checked: usize,
        accepted: usize,
    },
    Done {
        reason: String,
        cached_tokens: usize,
    },
    Error(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Progress {
    Queued,
    Admitted(Option<tokio::time::Instant>),
    Stalled,
}

impl Progress {
    fn deadline(self) -> Option<tokio::time::Instant> {
        match self {
            Self::Admitted(end) => end,
            _ => None,
        }
    }
    fn stopped(self) -> bool {
        self == Self::Stalled
            || self
                .deadline()
                .is_some_and(|end| end <= tokio::time::Instant::now())
    }
}

#[derive(Clone)]
pub struct Replies {
    tx: mpsc::Sender<Event>,
    status: watch::Sender<Progress>,
    budget: Option<Duration>,
    metrics: Arc<Metrics>,
    #[cfg(feature = "native")]
    pub(crate) submitted: std::time::Instant,
}

struct Inbox {
    rx: mpsc::Receiver<Event>,
    status: watch::Receiver<Progress>,
}

fn responses(metrics: &Arc<Metrics>, budget: Option<Duration>) -> (Replies, Inbox) {
    let (tx, rx) = mpsc::channel(1024);
    let (status, signal) = watch::channel(Progress::Queued);
    (
        Replies {
            tx,
            status,
            budget,
            metrics: metrics.clone(),
            #[cfg(feature = "native")]
            submitted: std::time::Instant::now(),
        },
        Inbox { rx, status: signal },
    )
}

impl Replies {
    pub(crate) fn admitted(&self) {
        self.status.send_if_modified(|s| {
            if *s == Progress::Queued {
                *s = Progress::Admitted(self.budget.map(|d| tokio::time::Instant::now() + d));
                true
            } else {
                false
            }
        });
    }

    pub fn send(&self, event: Event) -> Result<(), mpsc::error::TrySendError<Event>> {
        use mpsc::error::TrySendError;
        let status = *self.status.borrow();
        if status.stopped() {
            return Err(TrySendError::Closed(event));
        }
        if status == Progress::Queued {
            self.admitted();
        }
        let token = matches!(event, Event::Token(_));
        let result = self.tx.try_send(event);
        if token && result.is_ok() {
            self.metrics.emitted();
        }
        result.inspect_err(|e| {
            if matches!(e, TrySendError::Full(_))
                && self.status.send_replace(Progress::Stalled) != Progress::Stalled
            {
                self.metrics.stalled();
            }
        })
    }

    pub fn is_closed(&self) -> bool {
        self.tx.is_closed() || self.status.borrow().stopped()
    }

    pub async fn closed(&self) {
        let mut signal = self.status.subscribe();
        loop {
            let progress = *signal.borrow_and_update();
            if progress.stopped() {
                return;
            }
            let wake = async {
                if let Some(end) = progress.deadline() {
                    tokio::time::sleep_until(end).await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
            tokio::select! {
                _ = self.tx.closed() => return,
                _ = wake => return,
                _ = signal.changed() => {}
            }
        }
    }
}

impl Inbox {
    async fn recv(&mut self) -> Option<Event> {
        let event = self.rx.recv().await;
        if *self.status.borrow() == Progress::Stalled {
            self.rx.close();
            return Some(Event::Error("response reader fell behind".into()));
        }
        event
    }

    fn close(&mut self) {
        self.rx.close();
    }
}

mod admission;
#[cfg(test)]
mod transport_tests;
use admission::Input;
pub use admission::Limits;
mod output;
mod realtime;
mod request;

mod transport;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path, Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, header::CACHE_CONTROL},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use qwen4_server::qwen4_tokenizer::Qwen4Tokenizer;
use serde_json::json;
use std::sync::Arc;
use tokio::net::TcpListener;

use request::Server;

impl Format {
    pub fn model_id(self) -> &'static str {
        match self {
            Self::Int8 => "Qwen4-35B-A3B-INT8",
            Self::Fp8 => "Qwen4-35B-A3B-FP8",
        }
    }
}

pub async fn serve_with_limits(
    listener: TcpListener,
    tok: Arc<Qwen4Tokenizer>,
    tx: mpsc::Sender<Job>,
    max_seq_len: usize,
    max_concurrent_slots: usize,
    format: Format,
) -> anyhow::Result<()> {
    serve_observed(
        (listener, None),
        tok,
        tx,
        max_seq_len,
        max_concurrent_slots,
        format,
        (Arc::default(), Limits::for_slots(max_concurrent_slots)),
    )
    .await
}

pub(crate) async fn serve_observed(
    (listener, admin): (TcpListener, Option<TcpListener>),
    tok: Arc<Qwen4Tokenizer>,
    tx: mpsc::Sender<Job>,
    max_seq_len: usize,
    max_concurrent_slots: usize,
    format: Format,
    observations: (Arc<Metrics>, Limits),
) -> anyhow::Result<()> {
    let tracker = observations.0.clone();
    let bind = listener.local_addr()?.ip();
    let limits = observations.1;
    let server = observed_state(
        tok,
        tx,
        max_seq_len,
        max_concurrent_slots,
        bind,
        format,
        observations,
    );
    let listeners = async {
        let router = server.clone().public_routes(admin.is_some());
        let main = transport::serve(listener, router, tracker.clone(), limits);
        if let Some(probe) = admin {
            let app = finish_routes(
                health_routes().route("/metrics", get(metrics::<true>)),
                server,
            );
            tokio::try_join!(main, transport::admin(probe, app, tracker.clone(), limits))?;
            Ok(())
        } else {
            main.await
        }
    };
    #[cfg(target_os = "linux")]
    tokio::select! {
        result=listeners=>result,
        exit=tracker.process.collect()=>match exit {},
    }
    #[cfg(not(target_os = "linux"))]
    listeners.await
}

pub fn router(
    tok: Arc<Qwen4Tokenizer>,
    tx: mpsc::Sender<Job>,
    max_seq_len: usize,
    max_concurrent_slots: usize,
    bind: std::net::IpAddr,
) -> Router {
    router_for(
        tok,
        tx,
        max_seq_len,
        max_concurrent_slots,
        bind,
        Format::Int8,
    )
}

pub fn router_for(
    tok: Arc<Qwen4Tokenizer>,
    tx: mpsc::Sender<Job>,
    max_seq_len: usize,
    max_concurrent_slots: usize,
    bind: std::net::IpAddr,
    format: Format,
) -> Router {
    Limits::for_slots(max_concurrent_slots).router(
        tok,
        tx,
        max_seq_len,
        max_concurrent_slots,
        bind,
        format,
    )
}

fn observed_state(
    tok: Arc<Qwen4Tokenizer>,
    tx: mpsc::Sender<Job>,
    max_seq_len: usize,
    max_concurrent_slots: usize,
    bind: std::net::IpAddr,
    format: Format,
    observations: (Arc<Metrics>, Limits),
) -> Arc<Server> {
    let max_seq_len = max_seq_len.min(observations.1.max_seq_len);
    Arc::new(Server {
        model: format.model_id(),
        max_output_tokens: max_seq_len.min(observations.1.max_output_tokens),
        tok,
        tx,
        max_seq_len,
        max_concurrent_slots,
        local_cache: bind.is_loopback(),
        metrics: observations.0,
        limits: observations.1,
        preparing: Arc::new(tokio::sync::Semaphore::new(observations.1.max_preparing)),
        fence: Default::default(),
        masks: Default::default(),
    })
}

fn health_routes() -> Router<Arc<Server>> {
    Router::new()
        .route("/health", get(health))
        .route("/ping", get(health))
        .route("/livez", get(liveness))
        .route("/readyz", get(health))
}

async fn models(State(s): State<Arc<Server>>) -> Response {
    let data = [json!({"id":s.model,"object":"model","owned_by":"perence"})];
    Json(json!({"object":"list","data":data})).into_response()
}

impl Server {
    fn public_routes(self: Arc<Self>, split: bool) -> Router {
        let mut app = health_routes();
        if !split {
            app = app.route("/metrics", get(metrics::<false>));
        }
        let app = app
            .route("/v1/models", get(models))
            .route("/v1/chat/completions", post(chat))
            .route("/v1/realtime", get(realtime::upgrade))
            .route("/v1/ws", get(realtime::upgrade))
            .route("/v1/prewarm", post(prewarm))
            .route("/v1/cache/run/{run}", delete(delete_run));
        finish_routes(app, self)
    }
}

fn finish_routes(app: Router<Arc<Server>>, server: Arc<Server>) -> Router {
    app.layer(DefaultBodyLimit::max(server.limits.request_bytes))
        .layer(axum::middleware::map_response(async |mut r: Response| {
            r.headers_mut()
                .entry(CACHE_CONTROL)
                .or_insert(HeaderValue::from_static("no-store"));
            r
        }))
        .with_state(server)
}

async fn metrics<const ADMIN: bool>(State(s): State<Arc<Server>>) -> Response {
    let capacity = s.tx.max_capacity();
    let mut output = s.metrics.render(
        !s.tx.is_closed(),
        s.max_concurrent_slots,
        capacity,
        capacity - s.tx.capacity(),
        s.limits.max_in_flight,
        s.limits.worker_timeout,
    );
    s.metrics
        .render_token_limits(&mut output, s.max_seq_len, s.max_output_tokens);
    crate::metrics::seconds(
        &mut output,
        "queue_timeout_seconds",
        "Admission deadline for preparation, queueing and slot acquisition.",
        s.limits.queue_timeout,
    );
    crate::metrics::seconds(
        &mut output,
        "inference_timeout_seconds",
        "Absolute inference budget after admission, or zero to disable.",
        s.limits.inference_timeout.unwrap_or_default(),
    );
    Metrics::render_input_limits(
        &mut output,
        s.limits.max_preparing,
        s.limits.request_bytes,
        s.limits.source_pixels,
    );
    s.metrics.transport.render(&mut output, s.limits.max_http);
    if ADMIN {
        s.metrics
            .admin
            .render_admin(&mut output, transport::ADMIN_CONNECTIONS);
    }
    s.metrics
        .transport
        .render_bodies(&mut output, s.limits.body_budget, s.limits.image_budget);
    s.metrics
        .sockets
        .render(&mut output, s.limits.max_websockets);
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        output,
    )
        .into_response()
}

async fn liveness(State(s): State<Arc<Server>>) -> Response {
    if s.live() {
        Json(json!({"status":"ok"})).into_response()
    } else {
        unavailable()
    }
}

async fn health(State(s): State<Arc<Server>>) -> Response {
    if !s.ready() {
        return unavailable();
    }
    Json(json!({
        "status":"ok","model":s.model,
        "max_seq_len":s.max_seq_len,"max_output_tokens":s.max_output_tokens,
        "max_concurrent_slots":s.max_concurrent_slots,
    }))
    .into_response()
}

fn fail(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = if status == StatusCode::TOO_MANY_REQUESTS {
        "rate_limit_error"
    } else if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    (
        status,
        Json(json!({"error":{"message":message.into(),"type":kind}})),
    )
        .into_response()
}

fn unavailable() -> Response {
    fail(
        StatusCode::SERVICE_UNAVAILABLE,
        "inference worker unavailable",
    )
}

async fn chat(State(s): State<Arc<Server>>, req: Request) -> Response {
    dispatch(s, req, Operation::Chat).await
}

async fn prewarm(State(s): State<Arc<Server>>, req: Request) -> Response {
    dispatch(s, req, Operation::Prewarm).await
}

async fn dispatch(s: Arc<Server>, req: Request, op: Operation) -> Response {
    let (mut output, request, _) = match s.admit(op, Input::Http(req)).await {
        Ok(v) => v,
        Err(e) => return e.response(),
    };
    let result = if matches!(op, Operation::Prewarm) {
        loop {
            let event = match output.receive().await {
                Ok(event) => event,
                Err(failure) => {
                    request.finish(failure.outcome());
                    break Err(failure);
                }
            };
            match event {
                Some(Event::Done { cached_tokens, .. }) => {
                    request.finish(Outcome::Success);
                    break Ok(Json(json!({"cached_tokens":cached_tokens})).into_response());
                }
                Some(Event::Error(msg)) => {
                    request.finish(Outcome::Error);
                    break Err(output::Failure::Worker(msg));
                }
                Some(_) => {}
                None => {
                    request.finish(Outcome::Unavailable);
                    return unavailable();
                }
            }
        }
    } else {
        output.request = Some(request);
        if output.stream {
            output.sse().await
        } else {
            output.complete().await
        }
    };
    result.unwrap_or_else(output::Failure::response)
}

async fn delete_run(
    State(s): State<Arc<Server>>,
    Path(run): Path<String>,
    headers: HeaderMap,
) -> Response {
    let request = match s.enter(Operation::Delete) {
        Ok(r) => r,
        Err(e) => return e.response(),
    };
    let (tx, mut rx) = responses(&s.metrics, None);
    let job = match s.delete_job(&headers, &run, tx) {
        Ok(job) => job,
        Err(e) => {
            request.finish(Outcome::Invalid);
            return fail(StatusCode::BAD_REQUEST, e);
        }
    };
    match tokio::time::timeout(s.limits.queue_timeout, s.enqueue(job)).await {
        Ok(Ok(())) => {}
        Ok(Err(_)) => {
            request.finish(Outcome::Unavailable);
            return unavailable();
        }
        Err(_) => {
            request.finish(Outcome::QueueTimeout);
            return admission::Rejection::Expired.response();
        }
    }
    let (status, response) = match rx.recv().await {
        Some(Event::Done { .. }) => (Outcome::Success, StatusCode::NO_CONTENT.into_response()),
        Some(Event::Error(msg)) => (Outcome::Error, fail(StatusCode::INTERNAL_SERVER_ERROR, msg)),
        _ => (Outcome::Unavailable, unavailable()),
    };
    request.finish(status);
    response
}

#[cfg(test)]
mod safety;
