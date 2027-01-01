//! Written by the GPU worker. Scrapes read bounded host-side snapshots and
//! never touch a native CUDA context, synchronize a stream or traverse a queue.
use super::{Histogram, counter, gauge};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Default)]
pub(crate) struct Engine {
    waiting: AtomicU64,
    waiting_vision: AtomicU64,
    blocked_kv: AtomicU64,
    kv_pauses: AtomicU64,
    blocked_vision: AtomicU64,
    oldest_waiting_us: AtomicU64,
    oldest_prefill_us: AtomicU64,
    images: AtomicU64,
    encoding: Histogram,
    greedy_rows: AtomicU64,
    ranked_rows: AtomicU64,
    logit_rows: AtomicU64,
    sampling: Histogram,
    prefill: AtomicU64,
    decode: AtomicU64,
    capacity: AtomicU64,
    free: AtomicU64,
    reserved: AtomicU64,
    bytes: AtomicU64,
    kv: AtomicU64,
    index: AtomicU64,
    prompt: AtomicU64,
    sequences: AtomicU64,
    evictions: AtomicU64,
    deferrals: AtomicU64,
    queue: Histogram,
    first_dispatch: Histogram,
    resume: Histogram,
    steps: [Histogram; 3],
    lexical: [Histogram; 3],
}

#[cfg(any(test, feature = "native"))]
impl Engine {
    pub(crate) fn capacity(&self, tokens: usize, bytes: usize, kv: usize, index: usize) {
        self.capacity.store(tokens as u64, Relaxed);
        self.bytes.store(bytes as u64, Relaxed);
        self.kv.store(kv as u64, Relaxed);
        self.index.store(index as u64, Relaxed);
    }

    pub(crate) fn state(
        &self,
        waiting: usize,
        prefill: usize,
        decode: usize,
        free: usize,
        reserved: usize,
    ) {
        if waiting == 0 {
            self.blocked(0, 0);
        }
        self.waiting.store(waiting as u64, Relaxed);
        self.prefill.store(prefill as u64, Relaxed);
        self.decode.store(decode as u64, Relaxed);
        self.free.store(free as u64, Relaxed);
        self.reserved.store(reserved as u64, Relaxed);
    }

    pub(crate) fn blocked(&self, kv: usize, vision: usize) {
        self.blocked_kv.store(kv as u64, Relaxed);
        self.blocked_vision.store(vision as u64, Relaxed);
    }

    pub(crate) fn backlog(
        &self,
        images: usize,
        oldest: std::time::Duration,
        prefill: std::time::Duration,
    ) {
        self.waiting_vision.store(images as u64, Relaxed);
        self.oldest_waiting_us
            .store(oldest.as_micros() as u64, Relaxed);
        self.oldest_prefill_us
            .store(prefill.as_micros() as u64, Relaxed);
    }

    pub(crate) fn encoded(&self, images: usize, elapsed: std::time::Duration) {
        self.images.fetch_add(images as u64, Relaxed);
        self.encoding.observe(elapsed.as_micros() as u64);
    }

    pub(crate) fn greedy(&self, rows: usize) {
        self.greedy_rows.fetch_add(rows as u64, Relaxed);
    }

    pub(crate) fn ranked(&self, rows: usize) {
        self.ranked_rows.fetch_add(rows as u64, Relaxed);
    }

    pub(crate) fn logits(&self, rows: usize) {
        self.logit_rows.fetch_add(rows as u64, Relaxed);
    }

    pub(crate) fn sampled(&self, elapsed: std::time::Duration) {
        self.sampling.observe(elapsed.as_micros() as u64);
    }

    pub(crate) fn admitted(&self, wait: std::time::Duration) {
        self.queue.observe(wait.as_micros() as u64);
    }

    pub(crate) fn dispatch(&self, first: bool, wait: std::time::Duration) {
        let hist = if first {
            &self.first_dispatch
        } else {
            &self.resume
        };
        hist.observe(wait.as_micros() as u64);
    }

    pub(crate) fn kv_hold(&self) {
        self.kv_pauses.fetch_add(1, Relaxed);
    }

    pub(crate) fn deferred(&self) {
        self.deferrals.fetch_add(1, Relaxed);
    }

    pub(crate) fn evicted(&self) {
        self.evictions.fetch_add(1, Relaxed);
    }

    pub(crate) fn step(
        &self,
        sequences: usize,
        prompt: usize,
        elapsed: std::time::Duration,
        lexical: Option<std::time::Duration>,
    ) {
        let kind = match (sequences, prompt) {
            (0, _) => 0,
            (_, 0) => 2,
            _ => 1,
        };
        self.steps[kind].observe(elapsed.as_micros() as u64);
        if let Some(duration) = lexical {
            self.lexical[kind].observe(duration.as_micros() as u64);
        }
        self.prompt.fetch_add(prompt as u64, Relaxed);
        self.sequences.fetch_add(sequences as u64, Relaxed);
    }
}

impl Engine {
    pub(super) fn render(&self, t: &mut String) {
        let free = self.free.load(Relaxed);
        let reserved = self.reserved.load(Relaxed);
        let prefill = self.prefill.load(Relaxed);
        let decode = self.decode.load(Relaxed);
        for (key, help, n) in [
            (
                "waiting_requests",
                "Requests waiting inside the worker, excluding the ingress channel.",
                self.waiting.load(Relaxed),
            ),
            (
                "waiting_vision_requests",
                "Requests with images inside the worker waiting for a slot.",
                self.waiting_vision.load(Relaxed),
            ),
            (
                "blocked_kv_requests",
                "Waiting jobs skipped in the last admission pass for insufficient unreserved KV.",
                self.blocked_kv.load(Relaxed),
            ),
            (
                "blocked_vision_requests",
                "Waiting jobs skipped in the last admission pass because image storage was busy.",
                self.blocked_vision.load(Relaxed),
            ),
            (
                "running_requests",
                "Occupied inference slots.",
                prefill + decode,
            ),
            (
                "prefilling_requests",
                "Occupied slots awaiting prefill completion.",
                prefill,
            ),
            (
                "decoding_requests",
                "Occupied slots with at least one generated token.",
                decode,
            ),
            (
                "kv_capacity_tokens",
                "Total attention pool capacity in tokens.",
                self.capacity.load(Relaxed),
            ),
            (
                "kv_free_tokens",
                "Unallocated attention pool tokens, including future reservations.",
                free,
            ),
            (
                "kv_reserved_tokens",
                "Unallocated tokens reserved for active requests.",
                reserved,
            ),
            (
                "kv_headroom_tokens",
                "Unallocated tokens less active reservations, before prefix eviction.",
                free.saturating_sub(reserved),
            ),
            (
                "device_allocated_bytes",
                "Device bytes reported by the engine at startup.",
                self.bytes.load(Relaxed),
            ),
            (
                "kv_reserved_bytes",
                "KV bytes reported at startup.",
                self.kv.load(Relaxed),
            ),
            (
                "index_reserved_bytes",
                "Index bytes reported at startup.",
                self.index.load(Relaxed),
            ),
        ] {
            gauge(t, key, help, n);
        }
        for (name, help, age) in [
            (
                "oldest_waiting_seconds",
                "Age since submission of the oldest job waiting inside the worker at its last dispatch.",
                &self.oldest_waiting_us,
            ),
            (
                "oldest_prefill_seconds",
                "Age since submission of the oldest slot still awaiting prefill completion at the last dispatch.",
                &self.oldest_prefill_us,
            ),
        ] {
            use std::fmt::Write;
            super::family(t, name, help, "gauge");
            let _ = writeln!(t, "perence_{name} {}", age.load(Relaxed) as f64 / 1e6);
        }
        counter(
            t,
            "encoded_images_total",
            "Images processed by completed vision encoder calls, excluding cache hits.",
            &self.images,
        );
        self.encoding.render(
            t,
            "vision_encode_seconds",
            "Host wall time per completed vision encoder invocation inside prefill.",
        );
        counter(
            t,
            "prefill_tokens_total",
            "Prompt rows processed including mixed steps.",
            &self.prompt,
        );
        counter(
            t,
            "decode_sequences_total",
            "Sequences participating in successful decode or mixed steps.",
            &self.sequences,
        );
        counter(
            t,
            "prefix_evictions_total",
            "Prefix evictions for KV capacity.",
            &self.evictions,
        );
        counter(
            t,
            "kv_admission_pauses_total",
            "Worker iterations that stopped admission to let an older KV reservation fit.",
            &self.kv_pauses,
        );
        counter(
            t,
            "prefill_deferrals_total",
            "Decode steps explicitly prioritized over eligible prefill requests.",
            &self.deferrals,
        );
        counter(
            t,
            "greedy_rows_total",
            "Target output rows returned as greedy token IDs, including verification rows.",
            &self.greedy_rows,
        );
        counter(
            t,
            "ranked_rows_total",
            "Target output rows returned as up to 32 ranked candidates, including verification rows.",
            &self.ranked_rows,
        );
        counter(
            t,
            "full_logit_rows_total",
            "Target output rows copied as full vocabulary scores to the host, including verification rows.",
            &self.logit_rows,
        );
        self.sampling.render(t,"decode_sampling_seconds","Host sampling, grammar updates and token delivery per decode or mixed step, excluding KV commit.");
        self.queue.render(
            t,
            "queue_duration_seconds",
            "Worker submission to slot admission for generation and prewarm.",
        );
        self.first_dispatch.render(
            t,
            "prefill_wait_seconds",
            "Slot admission to first prefill dispatch, including prefix replays.",
        );
        self.resume.render(
            t,
            "prefill_resume_wait_seconds",
            "Time from a partial prefill completing to scheduling its next fragment.",
        );
        for (h, key) in self.lexical.iter().zip([
            "prefill_ple_seconds",
            "mixed_ple_seconds",
            "decode_ple_seconds",
        ]) {
            h.render(
                t,
                key,
                "Host PLE gather time in completed target steps, excluding prefix-only replay.",
            );
        }
        for (h, key) in self.steps.iter().zip([
            "prefill_step_seconds",
            "mixed_step_seconds",
            "decode_step_seconds",
        ]) {
            h.render(
                t,
                key,
                "Worker wall time per completed step, including host processing.",
            );
        }
    }
}
