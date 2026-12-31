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

const OPERATIONS: [&str; 4] = ["chat", "realtime", "prewarm", "delete"];
const OUTCOMES: [&str; 5] = ["success", "invalid", "unavailable", "error", "cancelled"];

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
}

// Record non-cumulative buckets. A token adds to just one bucket, not to every
// larger one. The scrape builds a monotone cumulative series from the snapshot.
const MICROS: [u64; 29] = [
    100,
    250,
    500,
    1_000,
    2_000,
    3_000,
    4_000,
    5_000,
    8_000,
    10_000,
    15_000,
    20_000,
    30_000,
    50_000,
    75_000,
    100_000,
    150_000,
    250_000,
    500_000,
    750_000,
    1_000_000,
    2_000_000,
    3_000_000,
    5_000_000,
    10_000_000,
    20_000_000,
    30_000_000,
    60_000_000,
    120_000_000,
];

#[derive(Default)]
struct Histogram {
    buckets: [AtomicU64; MICROS.len() + 1],
    sum: AtomicU64,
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

fn counter(text: &mut String, name: &str, help: &str, value: &AtomicU64) {
    family(text, name, help, "counter");
    let _ = writeln!(text, "perence_{name} {}", value.load(Relaxed));
}

#[derive(Default)]
pub(crate) struct Metrics {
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

impl Metrics {
    pub(crate) fn begin(self: &Arc<Self>, op: Operation) -> Request {
        self.in_flight.fetch_add(1, Relaxed);
        Request {
            metrics: self.clone(),
            op,
            result: Outcome::Cancelled,
            start: Instant::now(),
            first: None,
            last: None,
        }
    }

    pub(crate) fn render(&self, ready: bool, slots: usize, capacity: usize, used: usize) -> String {
        let mut text = String::with_capacity(12_288);
        let t = &mut text;
        gauge(
            t,
            "ready",
            "Whether the worker can serve requests.",
            u64::from(ready),
        );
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
            "requests_in_flight",
            "Started requests without a terminal response.",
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

/// Move into the response stream so an HTTP 200 cannot hide a later stream
/// failure. A dropped handler or abandoned body has no explicit terminal event.
pub(crate) struct Request {
    metrics: Arc<Metrics>,
    op: Operation,
    result: Outcome,
    start: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
}

impl Request {
    pub(crate) fn finish(mut self, outcome: Outcome) {
        self.result = outcome;
    }

    pub(crate) fn token(&mut self, now: Instant) {
        if let Some(previous) = self.last {
            self.metrics
                .interval
                .observe((now - previous).as_micros() as u64);
        } else {
            self.metrics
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
        let m = &self.metrics;
        m.duration.observe(self.start.elapsed().as_micros() as u64);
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
        self.metrics.outcomes[self.op as usize][self.result as usize].fetch_add(1, Relaxed);
        self.metrics.in_flight.fetch_sub(1, Relaxed);
    }
}
