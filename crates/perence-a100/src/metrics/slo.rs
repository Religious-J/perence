//! Joint latency objectives for an individual completed generation. A request
//! satisfying three separate P95s need not satisfy all three objectives.
use super::{Request, counter, family, gauge};
use std::{
    fmt::Write,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Duration,
};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Limits {
    pub(crate) ttft: Duration,
    pub(crate) tpot: Duration,
    pub(crate) gap: Duration,
    pub(crate) duration: Duration,
}

const OBJECTIVES: [&str; 4] = ["ttft", "tpot", "gap", "duration"];
const RESULTS: [&str; 3] = ["met", "missed", "empty"];

impl Limits {
    fn values(self) -> [Duration; OBJECTIVES.len()] {
        [self.ttft, self.tpot, self.gap, self.duration]
    }

    fn enabled(self) -> bool {
        self.values().iter().any(|limit| !limit.is_zero())
    }
}

#[derive(Default)]
pub(crate) struct Slo {
    pub(crate) limits: OnceLock<Limits>,
    met: AtomicU64,
    missed: AtomicU64,
    empty: AtomicU64,
    tokens: AtomicU64,
    violations: [AtomicU64; OBJECTIVES.len()],
}

impl Slo {
    pub(super) fn observe(&self, r: &Request, elapsed: Duration, tokens: usize) {
        let Some(limits) = self.limits.get().filter(|l| l.enabled()) else {
            return;
        };
        let (Some(first), Some(last), Some(intervals)) = (r.first, r.last, tokens.checked_sub(1))
        else {
            self.empty.fetch_add(1, Relaxed);
            return;
        };

        // Compare the exact ratio to the requested bound. Ceiling division
        // avoids both truncation at a threshold and multiplying by length.
        let mean_ns = (last - first).as_nanos().div_ceil(intervals.max(1) as u128);
        let measured = [
            (first - r.start).as_nanos(),
            mean_ns,
            r.max_gap.as_nanos(),
            elapsed.as_nanos(),
        ];
        let mut met = true;
        for ((value, limit), count) in measured
            .into_iter()
            .zip(limits.values())
            .zip(&self.violations)
        {
            if !limit.is_zero() && value > limit.as_nanos() {
                count.fetch_add(1, Relaxed);
                met = false;
            }
        }
        if met {
            self.met.fetch_add(1, Relaxed);
            self.tokens.fetch_add(tokens as u64, Relaxed);
        } else {
            self.missed.fetch_add(1, Relaxed);
        }
    }

    pub(super) fn render(&self, t: &mut String) {
        let limits = self.limits.get().copied().unwrap_or_default();
        gauge(
            t,
            "slo_enabled",
            "Whether any server-side latency objective is enabled.",
            u64::from(limits.enabled()),
        );
        family(
            t,
            "slo_threshold_seconds",
            "Generation latency target by objective. Zero disables the objective.",
            "gauge",
        );
        for (objective, limit) in OBJECTIVES.into_iter().zip(limits.values()) {
            let _ = writeln!(
                t,
                "perence_slo_threshold_seconds{{objective=\"{objective}\"}} {}",
                limit.as_secs_f64()
            );
        }
        family(
            t,
            "slo_requests_total",
            "Successful generations by joint result when latency objectives are enabled.",
            "counter",
        );
        for (result, n) in RESULTS
            .into_iter()
            .zip([&self.met, &self.missed, &self.empty])
        {
            let _ = writeln!(
                t,
                "perence_slo_requests_total{{result=\"{result}\"}} {}",
                n.load(Relaxed)
            );
        }
        counter(
            t,
            "slo_output_tokens_total",
            "Output tokens of nonempty successful generations meeting all enabled latency objectives.",
            &self.tokens,
        );
        family(
            t,
            "slo_misses_total",
            "Successful generations exceeding each latency target. One request may miss several.",
            "counter",
        );
        for (objective, n) in OBJECTIVES.into_iter().zip(&self.violations) {
            let _ = writeln!(
                t,
                "perence_slo_misses_total{{objective=\"{objective}\"}} {}",
                n.load(Relaxed)
            );
        }
    }
}
