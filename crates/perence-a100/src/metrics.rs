//! Per-server metrics for the native Ampere/Hopper HTTP service.
//!
//! Only fixed labels appear on the wire. Do not attach a run, tenant, path,
//! prompt, model output, error string or any other user-provided label.
use std::{
    fmt::Write,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};

#[cfg(target_os = "linux")]
mod cgroup;
#[cfg(all(target_os = "linux", test))]
mod cgroup_tests;
mod engine;
mod info;
pub(crate) use info::RuntimeInfo;
#[cfg(target_os = "linux")]
mod process;
#[cfg(all(target_os = "linux", test))]
mod process_tests;
mod progress;
pub(crate) mod slo;
#[cfg(test)]
mod slo_tests;
mod sockets;
mod transport;
pub(crate) use progress::Progress;
pub(crate) use sockets::Sockets;
pub(crate) use transport::{ByteLease, HttpLease, Transport};

const OPERATIONS: [&str; 4] = ["chat", "realtime", "prewarm", "delete"];
const OUTCOMES: [&str; 8] = [
    "success",
    "invalid",
    "unavailable",
    "error",
    "cancelled",
    "overloaded",
    "queue_timeout",
    "inference_timeout",
];

#[derive(Clone, Copy)]
pub(crate) enum Operation {
    Chat,
    Realtime,
    Prewarm,
    Delete,
}

#[derive(Clone, Copy)]
pub(crate) enum Outcome {
    Success,
    Invalid,
    Unavailable,
    Error,
    Cancelled,
    Overloaded,
    QueueTimeout,
    InferenceTimeout,
}

// Record non-cumulative buckets. A token adds to just one bucket, not to every
// larger one. The scrape builds a monotone cumulative series from the snapshot.
const MICROS: [u64; 47] = [
    100,
    250,
    500,
    1_000,
    1_500,
    2_000,
    2_500,
    3_000,
    3_500,
    4_000,
    5_000,
    6_000,
    8_000,
    10_000,
    12_000,
    15_000,
    20_000,
    25_000,
    30_000,
    40_000,
    50_000,
    60_000,
    75_000,
    100_000,
    125_000,
    150_000,
    200_000,
    250_000,
    350_000,
    500_000,
    750_000,
    1_000_000,
    1_500_000,
    2_000_000,
    3_000_000,
    4_000_000,
    5_000_000,
    7_500_000,
    10_000_000,
    15_000_000,
    20_000_000,
    25_000_000,
    30_000_000,
    45_000_000,
    60_000_000,
    90_000_000,
    120_000_000,
];

struct Histogram {
    buckets: [AtomicU64; MICROS.len() + 1],
    sum: AtomicU64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            sum: AtomicU64::new(0),
        }
    }
}

impl Histogram {
    fn observe(&self, us: u64) {
        let index = MICROS.partition_point(|&upper| upper < us);
        self.sum.fetch_add(us, Relaxed);
        self.buckets[index].fetch_add(1, Relaxed);
    }

    fn render(&self, text: &mut String, name: &str, help: &str) {
        family(text, name, help, "histogram");
        let mut count = 0;
        for (upper, value) in MICROS.iter().zip(&self.buckets) {
            count += value.load(Relaxed);
            let bound = *upper as f64 / 1e6;
            let _ = writeln!(text, "perence_{name}_bucket{{le=\"{bound}\"}} {count}");
        }
        count += self.buckets[MICROS.len()].load(Relaxed);
        let sum = self.sum.load(Relaxed) as f64 / 1e6;
        let _ = writeln!(text, "perence_{name}_bucket{{le=\"+Inf\"}} {count}");
        let _ = writeln!(text, "perence_{name}_sum {sum}");
        let _ = writeln!(text, "perence_{name}_count {count}");
    }
}

fn family(text: &mut String, name: &str, help: &str, kind: &str) {
    let _ = writeln!(text, "# HELP perence_{name} {help}");
    let _ = writeln!(text, "# TYPE perence_{name} {kind}");
}

fn gauge(text: &mut String, name: &str, help: &str, value: u64) {
    family(text, name, help, "gauge");
    let _ = writeln!(text, "perence_{name} {value}");
}

pub(crate) fn seconds(text: &mut String, name: &str, help: &str, value: std::time::Duration) {
    family(text, name, help, "gauge");
    let _ = writeln!(text, "perence_{name} {}", value.as_secs_f64());
}

fn counter(text: &mut String, name: &str, help: &str, value: &AtomicU64) {
    family(text, name, help, "counter");
    let _ = writeln!(text, "perence_{name} {}", value.load(Relaxed));
}

#[derive(Default)]
pub(crate) struct Metrics {
    pub(crate) runtime: std::sync::OnceLock<RuntimeInfo>,
    pub(crate) slo: slo::Slo,
    pub(crate) engine: engine::Engine,
    pub(crate) sockets: Arc<Sockets>,
    pub(crate) transport: Arc<Transport>,
    pub(crate) admin: Arc<Transport>,
    pub(crate) progress: Progress,
    #[cfg(target_os = "linux")]
    pub(crate) process: process::Process,
    stalled: AtomicU64,
    emitted: AtomicU64,
    preparing: AtomicU64,
    preparation_wait: Histogram,
    waiting_preparation: AtomicU64,
    prepared_images: AtomicU64,
    image_tokens: AtomicU64,
    output_rejections: AtomicU64,
    context_rejections: AtomicU64,
    preparation: Histogram,
    outcomes: [[AtomicU64; OUTCOMES.len()]; OPERATIONS.len()],
    in_flight: AtomicU64,
    prompt: AtomicU64,
    cached: AtomicU64,
    generated: AtomicU64,
    drafted: AtomicU64,
    checked: AtomicU64,
    accepted: AtomicU64,
    duration: Histogram,
    first: Histogram,
    per_token: Histogram,
    interval: Histogram,
}

fn reserve(counter: &AtomicU64, limit: usize) -> bool {
    reserve_amount(counter, 1, limit as u64)
}

fn reserve_amount(counter: &AtomicU64, amount: u64, limit: u64) -> bool {
    let mut seen = counter.load(Relaxed);
    while let Some(next) = seen.checked_add(amount).filter(|&n| n <= limit) {
        match counter.compare_exchange_weak(
            seen,
            next,
            std::sync::atomic::Ordering::SeqCst,
            Relaxed,
        ) {
            Ok(_) => return true,
            Err(current) => seen = current,
        }
    }
    false
}

impl Metrics {
    pub(crate) fn wait_for_preparation(&self) -> PreparationWait<'_> {
        self.waiting_preparation.fetch_add(1, Relaxed);
        PreparationWait(self, Instant::now())
    }

    pub(crate) fn rejected_context(&self) {
        self.context_rejections.fetch_add(1, Relaxed);
    }

    pub(crate) fn rejected_output(&self) {
        self.output_rejections.fetch_add(1, Relaxed);
    }

    pub(crate) fn render_token_limits(&self, t: &mut String, context: usize, output: usize) {
        gauge(
            t,
            "max_seq_len",
            "Maximum KV positions a single request may occupy.",
            context as u64,
        );
        gauge(
            t,
            "max_output_tokens",
            "Maximum completion length requested by one client.",
            output as u64,
        );
        counter(
            t,
            "context_limit_rejections_total",
            "Requests exceeding the per-request context limit.",
            &self.context_rejections,
        );
        counter(
            t,
            "output_limit_rejections_total",
            "Requests exceeding the per-request completion limit.",
            &self.output_rejections,
        );
    }

    pub(crate) fn render_input_limits(t: &mut String, tasks: usize, bytes: usize, pixels: u64) {
        gauge(
            t,
            "max_preparing",
            "Maximum synchronous CPU preparation tasks.",
            tasks as u64,
        );
        gauge(
            t,
            "max_request_bytes",
            "Maximum HTTP request body bytes.",
            bytes as u64,
        );
        gauge(
            t,
            "max_source_pixels",
            "Cumulative source pixel limit per prepared request.",
            pixels,
        );
    }

    pub(crate) fn emitted(&self) {
        self.emitted.fetch_add(1, Relaxed);
    }

    pub(crate) fn stalled(&self) {
        self.stalled.fetch_add(1, Relaxed);
    }

    pub(crate) fn begin(self: &Arc<Self>, op: Operation, limit: usize) -> Result<Request, ()> {
        if !reserve(&self.in_flight, limit) {
            self.outcomes[op as usize][Outcome::Overloaded as usize].fetch_add(1, Relaxed);
            return Err(());
        }
        Ok(Request {
            lease: Arc::new(Lease(self.clone())),
            op,
            result: Outcome::Cancelled,
            start: Instant::now(),
            first: None,
            last: None,
            max_gap: std::time::Duration::ZERO,
        })
    }

    pub(crate) fn render(
        &self,
        connected: bool,
        slots: usize,
        capacity: usize,
        used: usize,
        limit: usize,
        worker_timeout: std::time::Duration,
    ) -> String {
        let busy = self.progress.busy_for();
        let live = connected && busy < worker_timeout;
        let draining = self.is_draining();
        let ready = live && !draining;
        let mut text = String::with_capacity(64 * 1024);
        let t = &mut text;
        if let Some(info) = self.runtime.get() {
            info.render(t);
        }
        self.slo.render(t);
        seconds(
            t,
            "worker_timeout_seconds",
            "Maximum busy interval without worker progress.",
            worker_timeout,
        );
        gauge(
            t,
            "ready",
            "Whether the worker can serve requests.",
            u64::from(ready),
        );
        gauge(
            t,
            "worker_live",
            "Worker connected and not stalled.",
            u64::from(live),
        );
        gauge(
            t,
            "draining",
            "Service refusing new work while draining.",
            u64::from(draining),
        );
        family(
            t,
            "worker_busy_seconds",
            "Age of the current worker iteration. Zero when idle.",
            "gauge",
        );
        let _ = writeln!(t, "perence_worker_busy_seconds {}", busy.as_secs_f64());
        gauge(
            t,
            "max_slots",
            "Maximum concurrent inference slots.",
            slots as u64,
        );
        gauge(
            t,
            "admission_capacity",
            "Capacity of the incoming worker channel.",
            capacity as u64,
        );
        gauge(
            t,
            "admission_used",
            "Jobs and reservations in the incoming worker channel.",
            used as u64,
        );
        gauge(
            t,
            "max_in_flight",
            "Maximum concurrent requests, including preparation and streaming.",
            limit as u64,
        );
        gauge(
            t,
            "requests_in_flight",
            "Admission leases held by requests or outstanding prompt preparation.",
            self.in_flight.load(Relaxed),
        );
        family(
            t,
            "requests_total",
            "Terminal requests by operation and outcome.",
            "counter",
        );
        for (op, series) in OPERATIONS.iter().zip(&self.outcomes) {
            for (result, value) in OUTCOMES.iter().zip(series) {
                let n = value.load(Relaxed);
                let _ = writeln!(
                    t,
                    "perence_requests_total{{operation=\"{op}\",outcome=\"{result}\"}} {n}"
                );
            }
        }
        counter(
            t,
            "prompt_tokens_total",
            "Input tokens in successful generations, including cache hits.",
            &self.prompt,
        );
        counter(
            t,
            "cached_tokens_total",
            "Reused input tokens in successful generations.",
            &self.cached,
        );
        counter(
            t,
            "emitted_tokens_total",
            "Non-EOS tokens sent to response queues, including ongoing or later cancelled requests.",
            &self.emitted,
        );
        counter(
            t,
            "generation_tokens_total",
            "Output tokens in successful generations.",
            &self.generated,
        );
        counter(
            t,
            "draft_tokens_total",
            "Proposed speculative tokens in successful generations.",
            &self.drafted,
        );
        counter(
            t,
            "checked_tokens_total",
            "Checked speculative tokens in successful generations.",
            &self.checked,
        );
        counter(
            t,
            "accepted_tokens_total",
            "Accepted speculative tokens in successful generations.",
            &self.accepted,
        );
        gauge(
            t,
            "waiting_preparation_requests",
            "Jobs waiting for CPU preparation capacity.",
            self.waiting_preparation.load(Relaxed),
        );
        self.preparation_wait.render(
            t,
            "preparation_wait_seconds",
            "Wait for a CPU preparation permit, including cancelled and timed out waits.",
        );
        gauge(
            t,
            "preparing_requests",
            "Submitted CPU prompt preparation tasks, including blocked and detached tasks.",
            self.preparing.load(Relaxed),
        );
        self.preparation.render(t,"prompt_preparation_seconds","Blocking task submission to prompt preparation exit, including executor wait and invalid inputs.");
        counter(
            t,
            "prepared_images_total",
            "Images in successfully prepared prompts before checking the prefix cache.",
            &self.prepared_images,
        );
        counter(
            t,
            "prepared_image_tokens_total",
            "Image tokens in successfully prepared prompts, including potential cache hits.",
            &self.image_tokens,
        );
        self.engine.render(t);
        #[cfg(target_os = "linux")]
        self.process.render(t);
        counter(
            t,
            "stalled_responses_total",
            "Responses terminated because the reader buffer filled.",
            &self.stalled,
        );
        self.duration.render(
            t,
            "request_duration_seconds",
            "Arrival to successful generation completion.",
        );
        self.first.render(
            t,
            "time_to_first_token_seconds",
            "Arrival to first model token at the response consumer.",
        );
        self.per_token.render(
            t,
            "time_per_output_token_seconds",
            "Mean time per output token after the first, per successful generation.",
        );
        self.interval.render(
            t,
            "inter_token_seconds",
            "Time between model tokens consumed by the API, including speculative bursts.",
        );
        text
    }
}

/// The blocking tokenizer may still own input after its HTTP peer goes away.
/// Hold capacity until both the request and its detached preparation are gone.
pub(crate) struct Lease(Arc<Metrics>);

pub(crate) struct PreparationWait<'a>(&'a Metrics, Instant);

impl Drop for PreparationWait<'_> {
    fn drop(&mut self) {
        self.0
            .preparation_wait
            .observe(self.1.elapsed().as_micros() as u64);
        self.0.waiting_preparation.fetch_sub(1, Relaxed);
    }
}

/// Moves into spawn_blocking. Dropping the async requester cannot stop work
/// already running on a blocking thread or prematurely release the lease.
pub(crate) struct Preparation {
    lease: Arc<Lease>,
    start: Instant,
}

impl Lease {
    pub(crate) fn preparing(self: Arc<Self>) -> Preparation {
        self.0.preparing.fetch_add(1, Relaxed);
        Preparation {
            lease: self,
            start: Instant::now(),
        }
    }
}

impl Preparation {
    pub(crate) fn images(&self, frames: &[crate::resize::Frame]) {
        if !frames.is_empty() {
            let tokens = frames
                .iter()
                .map(|frame| {
                    let (t, h, w) = frame.grid_thw;
                    t * h * w / 4
                })
                .sum::<usize>();
            let m = &self.lease.0;
            m.prepared_images.fetch_add(frames.len() as u64, Relaxed);
            m.image_tokens.fetch_add(tokens as u64, Relaxed);
        }
    }
}

impl Drop for Preparation {
    fn drop(&mut self) {
        let m = &self.lease.0;
        m.preparation
            .observe(self.start.elapsed().as_micros() as u64);
        m.preparing.fetch_sub(1, Relaxed);
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.0.release();
    }
}

/// Move into the response stream so an HTTP 200 cannot hide a later stream
/// failure. A dropped handler or abandoned body has no explicit terminal event.
pub(crate) struct Request {
    pub(crate) lease: Arc<Lease>,
    op: Operation,
    result: Outcome,
    start: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    max_gap: std::time::Duration,
}

impl Request {
    pub(crate) fn finish(mut self, outcome: Outcome) {
        self.result = outcome;
    }

    pub(crate) fn token(&mut self, now: Instant) {
        if let Some(previous) = self.last {
            let gap = now - previous;
            self.max_gap = self.max_gap.max(gap);
            self.lease.0.interval.observe(gap.as_micros() as u64);
        } else {
            self.lease
                .0
                .first
                .observe((now - self.start).as_micros() as u64);
            self.first = Some(now);
        }
        self.last = Some(now);
    }

    pub(crate) fn generated(
        self,
        prompt: usize,
        cached: usize,
        tokens: usize,
        draft: Option<(usize, usize, usize)>,
    ) {
        let m = &self.lease.0;
        let elapsed = self.start.elapsed();
        m.duration.observe(elapsed.as_micros() as u64);
        m.slo.observe(&self, elapsed, tokens);
        m.prompt.fetch_add(prompt as u64, Relaxed);
        m.cached.fetch_add(cached as u64, Relaxed);
        m.generated.fetch_add(tokens as u64, Relaxed);
        if let Some((drafted, checked, accepted)) = draft {
            m.drafted.fetch_add(drafted as u64, Relaxed);
            m.checked.fetch_add(checked as u64, Relaxed);
            m.accepted.fetch_add(accepted as u64, Relaxed);
        }
        if let (Some(first), Some(last)) = (self.first, self.last)
            && tokens > 1
        {
            m.per_token
                .observe((last - first).as_micros() as u64 / (tokens as u64 - 1));
        }
        self.finish(Outcome::Success);
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        self.lease.0.outcomes[self.op as usize][self.result as usize].fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn native_settings_report_only_bounded_modes_and_process_timings() {
        use crate::{policy::PrefillSchedule, weights::Format};
        use qwen4_core::KvCacheDType;
        let now = Instant::now();
        for (format, official, kv, steps, expected) in [
            (
                Format::Fp8,
                true,
                KvCacheDType::BF16,
                Some(3),
                "weights=\"official_fp8\",kv=\"bf16\",scheduler=\"h20\",draft=\"3\",loader=\"direct\"",
            ),
            (
                Format::Fp8,
                false,
                KvCacheDType::FP8E4M3,
                None,
                "weights=\"row_fp8\",kv=\"fp8_e4m3\",scheduler=\"h20\",draft=\"auto\",loader=\"image\"",
            ),
            (
                Format::Int8,
                false,
                KvCacheDType::BF16,
                Some(0),
                "weights=\"int8\",kv=\"bf16\",scheduler=\"legacy\",draft=\"0\",loader=\"image\"",
            ),
        ] {
            let m = Metrics::default();
            let scrape = || m.render(true, 64, 256, 0, 320, Duration::from_secs(60));
            assert!(!scrape().contains("perence_server_info"));
            m.runtime
                .set(RuntimeInfo {
                    format,
                    official,
                    kv,
                    direct: official,
                    steps,
                    schedule: PrefillSchedule::select(true, format == Format::Fp8, 78, None),
                    graphs: true,
                    chunk: 8192,
                    active_chunk: None,
                    prefixes: 12,
                    started: now - Duration::from_secs(2),
                    ready: now,
                    drain: Duration::from_millis(1234),
                })
                .unwrap();
            let text = scrape();
            assert!(text.contains(&format!("perence_server_info{{{expected}}} 1\n")));
            for line in [
                "perence_cuda_graphs_enabled 1",
                "perence_chunk_tokens 8192",
                "perence_active_chunk_tokens 0",
                "perence_prefix_slots 12",
                "perence_startup_duration_seconds 2",
                "perence_worker_timeout_seconds 60",
                "perence_drain_timeout_seconds 1.234",
            ] {
                assert!(text.lines().any(|l| l == line), "{line}");
            }
            assert_eq!(
                text.lines()
                    .filter(|l| l.starts_with("perence_server_info{"))
                    .count(),
                1
            );
            assert!(text.lines().any(|l| {
                l.strip_prefix("perence_uptime_seconds ")
                    .is_some_and(|n| n.parse::<f64>().unwrap() >= 2.0)
            }));
            assert!(text.lines().filter(|l| !l.starts_with('#')).count() < 1600);
        }
    }

    #[test]
    fn serving_buckets_cover_decode_and_multisecond_queue_tails() {
        assert!(MICROS.windows(2).all(|w| w[0] < w[1]));
        for bound in [
            1500, 2500, 3500, 12000, 25000, 40000, 125000, 200000, 350000, 1500000, 4000000,
            7500000, 15000000, 25000000, 45000000, 90000000,
        ] {
            assert!(MICROS.contains(&bound), "{bound}");
        }
    }

    #[test]
    fn prefix_replay_is_not_a_zero_cost_lexical_lookup() {
        let m = Metrics::default();
        m.engine.step(0, 0, Duration::from_millis(2), None);
        let t = m.render(true, 2, 2, 0, 2, Duration::from_secs(30));
        assert!(t.contains("perence_prefill_step_seconds_count 1\n"));
        assert!(t.contains("perence_prefill_ple_seconds_count 0\n"));
    }

    #[test]
    fn engine_snapshot_distinguishes_idle_slots_kv_and_step_kinds() {
        let m = Metrics::default();
        let elapsed = Duration::from_millis(27);
        m.engine.capacity(16384, 8000, 2000, 1200);
        m.engine.state(7, 2, 3, 11008, 4096);
        m.engine.blocked(3, 2);
        m.engine.admitted(Duration::from_millis(300));
        m.engine.dispatch(true, Duration::from_millis(413));
        m.engine.dispatch(false, Duration::from_millis(2750));
        m.engine.dispatch(false, Duration::from_millis(150));
        m.engine
            .step(0, 1024, elapsed, Some(Duration::from_micros(320)));
        m.engine
            .step(8, 992, elapsed, Some(Duration::from_micros(162)));
        m.engine
            .step(7, 0, elapsed, Some(Duration::from_micros(48)));
        m.engine.evicted();
        m.engine.deferred();
        m.engine.kv_hold();
        m.engine.kv_hold();
        m.engine
            .backlog(2, Duration::from_millis(57), Duration::from_millis(1200));
        m.engine.encoded(3, elapsed);
        m.engine.greedy(17);
        m.engine.greedy(3);
        m.engine.ranked(13);
        m.engine.logits(9);
        m.engine.sampled(Duration::from_micros(95));
        m.engine.sampled(Duration::from_micros(4905));
        let text = m.render(true, 16, 64, 1, 80, Duration::from_secs(120));
        for item in [
            "waiting_requests 7",
            "blocked_kv_requests 3",
            "blocked_vision_requests 2",
            "kv_headroom_tokens 6912",
            "waiting_vision_requests 2",
            "oldest_waiting_seconds 0.057",
            "oldest_prefill_seconds 1.2",
            "encoded_images_total 3",
            "greedy_rows_total 20",
            "ranked_rows_total 13",
            "full_logit_rows_total 9",
            "prefill_ple_seconds_count 1",
            "mixed_ple_seconds_count 1",
            "decode_ple_seconds_count 1",
            "prefill_ple_seconds_sum 0.00032",
            "mixed_ple_seconds_sum 0.000162",
            "decode_ple_seconds_sum 0.000048",
            "decode_sampling_seconds_count 2",
            "decode_sampling_seconds_sum 0.005",
            "vision_encode_seconds_count 1",
            "vision_encode_seconds_sum 0.027",
            "running_requests 5",
            "prefilling_requests 2",
            "decoding_requests 3",
            "kv_capacity_tokens 16384",
            "kv_free_tokens 11008",
            "kv_reserved_tokens 4096",
            "device_allocated_bytes 8000",
            "kv_reserved_bytes 2000",
            "index_reserved_bytes 1200",
            "queue_duration_seconds_sum 0.3",
            "queue_duration_seconds_count 1",
            "prefill_wait_seconds_count 1",
            "prefill_wait_seconds_sum 0.413",
            "prefill_resume_wait_seconds_count 2",
            "prefill_resume_wait_seconds_sum 2.9",
            "prefill_step_seconds_sum 0.027",
            "mixed_step_seconds_count 1",
            "decode_step_seconds_count 1",
            "prefill_tokens_total 2016",
            "decode_sequences_total 15",
            "prefix_evictions_total 1",
            "prefill_deferrals_total 1",
            "kv_admission_pauses_total 2",
        ] {
            assert!(
                text.lines()
                    .any(|s| s.strip_prefix("perence_") == Some(item)),
                "{item}"
            );
        }
        m.engine.state(0, 0, 0, 16384, 0);
        m.engine.backlog(0, Duration::ZERO, Duration::ZERO);
        let text = m.render(true, 16, 64, 0, 80, Duration::from_secs(120));
        assert!(text.contains("perence_running_requests 0\n"));
        assert!(text.contains("perence_oldest_waiting_seconds 0\n"));
        assert!(text.contains("perence_waiting_vision_requests 0\n"));
        assert!(text.contains("perence_oldest_prefill_seconds 0\n"));
        assert!(text.contains("perence_kv_free_tokens 16384\n"));
        assert!(text.contains("perence_blocked_kv_requests 0\n"));
        assert!(text.contains("perence_blocked_vision_requests 0\n"));
        m.engine.state(0, 0, 0, 1, 2);
        let text = m.render(true, 16, 64, 0, 80, Duration::from_secs(120));
        assert!(text.contains("perence_kv_headroom_tokens 0\n"));
    }

    #[test]
    fn bucket_boundary_is_inclusive_and_cumulative_during_updates() {
        let hist = Arc::new(Histogram::default());
        hist.observe(100);
        hist.observe(101);
        hist.observe(121_000_000);
        let mut text = String::new();
        hist.render(&mut text, "h", "test");
        assert!(text.contains("perence_h_bucket{le=\"0.0001\"} 1\n"));
        assert!(text.contains("perence_h_bucket{le=\"0.00025\"} 2\n"));
        assert!(text.contains("perence_h_bucket{le=\"+Inf\"} 3\n"));
        let threads: Vec<_> = (0..4)
            .map(|id| {
                let h = hist.clone();
                std::thread::spawn(move || {
                    for i in 0..10_000 {
                        h.observe(i + id);
                    }
                })
            })
            .collect();
        for _ in 0..50 {
            text.clear();
            hist.render(&mut text, "h", "test");
            let counts: Vec<u64> = text
                .lines()
                .filter(|s| s.starts_with("perence_h_bucket") || s.starts_with("perence_h_count"))
                .map(|s| s.rsplit_once(' ').unwrap().1.parse().unwrap())
                .collect();
            assert!(counts.is_sorted());
            assert_eq!(counts[counts.len() - 1], counts[counts.len() - 2]);
        }
        for t in threads {
            t.join().unwrap();
        }
        text.clear();
        hist.render(&mut text, "h", "test");
        assert!(text.contains("perence_h_count 40003\n"));
    }
}
