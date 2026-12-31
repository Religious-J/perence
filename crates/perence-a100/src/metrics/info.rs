//! One immutable snapshot per native serving process. The possible label
//! values are bounded by model enums and validated launch parameters.
use super::{family, gauge, seconds};
use crate::{policy::PrefillSchedule, weights::Format};
use qwen4_core::KvCacheDType;
use std::{
    fmt::Write,
    time::{Duration, Instant},
};

#[derive(Debug)]
pub(crate) struct RuntimeInfo {
    pub(crate) format: Format,
    pub(crate) official: bool,
    pub(crate) kv: KvCacheDType,
    pub(crate) schedule: PrefillSchedule,
    pub(crate) steps: Option<usize>,
    pub(crate) direct: bool,
    pub(crate) graphs: bool,
    pub(crate) chunk: usize,
    pub(crate) active_chunk: Option<usize>,
    pub(crate) prefixes: usize,
    pub(crate) started: Instant,
    pub(crate) ready: Instant,
    pub(crate) drain: Duration,
}

impl RuntimeInfo {
    pub(super) fn render(&self, t: &mut String) {
        let weights = match (self.format, self.official) {
            (Format::Int8, _) => "int8",
            (Format::Fp8, true) => "official_fp8",
            (Format::Fp8, false) => "row_fp8",
        };
        let kv = match self.kv {
            KvCacheDType::BF16 => "bf16",
            KvCacheDType::FP8E4M3 => "fp8_e4m3",
        };
        let schedule = match self.schedule {
            PrefillSchedule::Legacy => "legacy",
            PrefillSchedule::H20 => "h20",
        };
        let draft = self
            .steps
            .map_or_else(|| "auto".to_owned(), |v| v.to_string());
        let loader = if self.direct { "direct" } else { "image" };
        family(
            t,
            "server_info",
            "Native inference settings. Draft is the configured cap or auto.",
            "gauge",
        );
        let _ = writeln!(
            t,
            "perence_server_info{{weights=\"{weights}\",kv=\"{kv}\",scheduler=\"{schedule}\",draft=\"{draft}\",loader=\"{loader}\"}} 1"
        );
        gauge(
            t,
            "cuda_graphs_enabled",
            "Whether CUDA graphs are enabled.",
            u64::from(self.graphs),
        );
        gauge(
            t,
            "chunk_tokens",
            "Maximum rows available to the worker per dispatch.",
            self.chunk as u64,
        );
        gauge(
            t,
            "active_chunk_tokens",
            "Fixed chunk size during decode, or zero for automatic.",
            self.active_chunk.unwrap_or(0) as u64,
        );
        gauge(
            t,
            "prefix_slots",
            "Configured prefix cache slots.",
            self.prefixes as u64,
        );
        seconds(
            t,
            "startup_duration_seconds",
            "Native process start to worker readiness, including weight loading.",
            self.ready.duration_since(self.started),
        );
        seconds(
            t,
            "uptime_seconds",
            "Elapsed time since native process start.",
            self.started.elapsed(),
        );
        seconds(
            t,
            "drain_timeout_seconds",
            "Deadline for graceful shutdown.",
            self.drain,
        );
    }
}
