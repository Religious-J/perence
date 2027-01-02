mod session;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use qwen4_server::{json_grammar::GrammarVocab, qwen4_tokenizer::Qwen4Tokenizer};
use tokio::sync::mpsc;
use zeroize::Zeroize;

use self::session::Session;
use crate::{
    cache::PAGE,
    device::{Device, Output, Prompt},
    http::{Action, Event, Job},
    policy::{MappingReuse, PrefillSchedule, Prefixes, PromptBurst, active_budget, intermediate},
};

#[derive(Clone, Copy)]
pub struct Config {
    pub format: crate::weights::Format,
    pub slots: usize,
    pub prefixes: usize,
    pub capacity: usize,
    pub steps: Option<usize>,
    pub active_chunk: Option<usize>,
    pub timings: bool,
}

struct Piece {
    index: usize,
    start: usize,
    end: usize,
    save: bool,
    output: Output,
}

#[derive(Default)]
struct Work {
    deferred: bool,
    pieces: Vec<Piece>,
    prompt: Prompt,
    output: Option<Output>,
}

#[cfg(target_os = "linux")]
impl Work {
    fn remaining<T>(&self, pending: Vec<(usize, T)>) -> impl Iterator<Item = T> {
        pending.into_iter().filter_map(|(index, item)| {
            (!self.pieces.iter().any(|p| p.index == index)).then_some(item)
        })
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn next_ple_candidates_keep_the_skipped_prompts_in_priority_order() {
    // At startup the available space may exceed the current window. Scanning
    // to its end need not mean that every pending request was selected.
    let mut work = Work::default();
    let pending = vec![(4, "A"), (1, "B"), (7, "C"), (3, "D")];
    for index in [4, 1] {
        work.pieces.push(Piece {
            index,
            start: 0,
            end: 1024,
            save: false,
            output: Output::Greedy,
        });
    }
    assert_eq!(
        work.remaining(pending.clone()).collect::<Vec<_>>(),
        ["C", "D"]
    );
    work.pieces[1].index = 7;
    assert_eq!(work.remaining(pending).collect::<Vec<_>>(), ["B", "D"]);
    assert!(work.remaining(vec![(4, "A"), (7, "C")]).next().is_none());
}

pub struct Worker {
    dev: Device,
    tokenizer: Arc<Qwen4Tokenizer>,
    vocab: Arc<GrammarVocab>,
    shortlist: Vec<i32>,
    cfg: Config,
    active: Vec<Session>,
    waiting: VecDeque<Job>,
    idle: BinaryHeap<Reverse<usize>>,
    cache: Prefixes,
    clock: usize,
    schedule: PrefillSchedule,
    burst_enabled: bool,
    pub(crate) metrics: Arc<crate::metrics::Metrics>,
}

impl Worker {
    pub fn new(
        dev: Device,
        tokenizer: Arc<Qwen4Tokenizer>,
        vocab: GrammarVocab,
        shortlist: Vec<i32>,
        cfg: Config,
    ) -> Self {
        let metrics = Arc::<crate::metrics::Metrics>::default();
        metrics.engine.capacity(
            dev.available(),
            dev.bytes,
            dev.kv_reserved,
            dev.index_reserved,
        );
        Self {
            metrics,
            dev,
            tokenizer,
            vocab: Arc::new(vocab),
            shortlist,
            cache: Prefixes::new(cfg.slots, cfg.prefixes),
            idle: (0..cfg.slots).map(Reverse).collect(),
            active: Vec::new(),
            waiting: VecDeque::new(),
            clock: 0,
            schedule: PrefillSchedule::Legacy,
            burst_enabled: false,
            cfg,
        }
    }

    pub(crate) fn configure_schedule(&mut self, automatic: bool) -> PrefillSchedule {
        // Device initialization has already validated the full GPU name.
        self.schedule = PrefillSchedule::select(
            automatic,
            self.cfg.format == crate::weights::Format::Fp8,
            crate::device::device_sms(),
            self.cfg.active_chunk,
        );
        self.burst_enabled = self.schedule.use_burst(
            self.dev.h20_large_batch(),
            self.cfg.steps,
            std::env::var_os("PERENCE_H20_BURST").as_deref(),
        );
        self.schedule
    }

    fn observe_state(&self) {
        let now = Instant::now();
        let mut oldest = now;
        let mut images = 0;
        for job in &self.waiting {
            oldest = oldest.min(job.response.submitted);
            images += usize::from(!job.images.is_empty());
        }
        let mut first = now;
        let mut decoding = 0;
        for s in &self.active {
            if s.decoding() {
                decoding += 1;
            } else {
                first = first.min(s.job.response.submitted);
            }
        }
        self.metrics.engine.backlog(
            images,
            now.duration_since(oldest),
            now.duration_since(first),
        );
        self.metrics.engine.state(
            self.waiting.len(),
            self.active.len() - decoding,
            decoding,
            self.dev.available(),
            self.reserved(),
        );
    }

    fn receive(&mut self, job: Job) -> Result<()> {
        if job.action == Action::Delete {
            let scope = job.scope.as_deref().context("missing delete identity")?;
            for slot in self.cache.delete(scope) {
                self.dev.clear(slot)?;
            }
            for task in self
                .waiting
                .iter_mut()
                .chain(self.active.iter_mut().map(|s| &mut s.job))
            {
                if task.scope.as_deref() == Some(scope) {
                    task.cache_write = false;
                    task.scope.zeroize();
                    task.visual.zeroize();
                }
            }
            let _ = job.response.send(Event::Done {
                reason: "stop".into(),
                cached_tokens: 0,
            });
        } else if !job.fits_context(self.cfg.capacity) {
            let _ = job.response.send(Event::Error(
                "requested sequence exceeds available context".into(),
            ));
        } else {
            self.waiting.push_back(job);
        }
        Ok(())
    }

    fn reap(&mut self) -> Result<()> {
        for slot in self.cache.expire(Instant::now()) {
            self.dev.clear(slot)?;
        }
        self.waiting.retain(|q| !q.response.is_closed());
        for i in (0..self.active.len()).rev() {
            if self.active[i].done || self.active[i].cancelled() {
                let s = self.active.swap_remove(i);
                self.dev.clear(s.slot)?;
                if !s.job.images.is_empty() {
                    self.dev.clear_images()?;
                }
                self.idle.push(Reverse(s.slot));
            }
        }
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.active
            .iter()
            .map(|s| s.max_pages() - self.dev.position(s.slot).next_multiple_of(PAGE))
            .sum()
    }

    fn evict(&mut self) -> Result<bool> {
        if let Some(slot) = self.cache.evict() {
            self.dev.clear(slot)?;
            self.metrics.engine.evicted();
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn admit(&mut self) -> Result<()> {
        let mut available = self.idle.len();
        let mut queued = self.waiting.len();
        let (mut blocked_kv, mut blocked_vision) = (0, 0);
        while available > 0 && queued > 0 {
            queued -= 1;
            let job = self.waiting.pop_front().unwrap();
            if job.response.is_closed() {
                continue;
            }
            if !job.images.is_empty() && self.active.iter().any(|s| !s.job.images.is_empty()) {
                blocked_vision += 1;
                self.waiting.push_back(job);
                continue;
            }
            let need = (job.tokens.len() + job.max_tokens.saturating_sub(1)).next_multiple_of(PAGE);
            let reserved = self.reserved();
            let n = job.tokens.len();
            let found = loop {
                let candidate = job
                    .scope
                    .as_deref()
                    .map(|k| {
                        self.cache
                            .probe(k, job.visual, &job.tokens[..n], Instant::now())
                    })
                    .unwrap_or_default();
                let shared = candidate.hit.map_or(0, |(_, len)| len / PAGE * PAGE);
                if reserved + need - shared <= self.dev.available() {
                    break Some(candidate);
                }
                if !self.evict()? {
                    break None;
                }
            };
            let Some(found) = found else {
                blocked_kv += 1;
                let hold = self.schedule.hold_for_kv(job.response.submitted.elapsed());
                self.waiting.push_back(job);
                if hold {
                    self.metrics.engine.kv_hold();
                    break;
                }
                continue;
            };
            job.response.admitted();
            self.metrics
                .engine
                .admitted(job.response.submitted.elapsed());
            let Reverse(slot) = *self.idle.peek().unwrap();
            let response = job.response.clone();
            let mut s = match Session::new(job, slot, &self.tokenizer, &self.shortlist) {
                Ok(s) => s,
                Err(_) => {
                    let _ = response.send(Event::Error("invalid image alignment".into()));
                    continue;
                }
            };
            if let Some((src, len)) = found.hit {
                self.dev.fork(src, slot)?;
                s.cached = len;
                s.job.clear_images();
            }
            let reusable = s.job.cache_write && self.cfg.prefixes > 0;
            let hopper = self.cfg.format == crate::weights::Format::Fp8;
            if reusable || (hopper && n > 2048) {
                if s.job.action == Action::Prewarm {
                    s.cuts.push(n);
                } else if n >= 16 {
                    let split = if hopper {
                        crate::policy::hopper_intermediate
                    } else {
                        intermediate
                    };
                    if s.job.visual.is_none()
                        && let Some(cut) = split(s.cached, found.common, n)
                    {
                        s.cuts.push(cut);
                    }
                    if reusable && n > s.cached {
                        s.cuts.push(n);
                    }
                }
            }
            if s.job.action == Action::Prewarm && s.cached == n {
                s.finish("stop");
            } else if s.job.action == Action::Generate {
                let _ = s.job.response.send(Event::Cached(s.cached));
            }
            s.due = self.clock;
            self.idle.pop();
            self.active.push(s);
            available -= 1;
        }
        self.schedule
            .restore_waiters(&mut self.waiting, blocked_kv + blocked_vision);
        self.metrics.engine.blocked(blocked_kv, blocked_vision);
        Ok(())
    }

    fn snapshot(&mut self, i: usize, end: usize) -> Result<bool> {
        if !self.active[i].job.cache_write
            || self.active[i].cancelled()
            || self.active[i].expiry.is_some_and(|t| t <= Instant::now())
        {
            return Ok(false);
        }
        if self.cfg.prefixes == 0 {
            return Ok(false);
        }
        if self.cache.slot().is_none() {
            self.evict()?;
        }
        if !end.is_multiple_of(PAGE) && self.dev.available() < self.reserved() + PAGE {
            return Ok(false);
        }
        let Some(slot) = self.cache.slot() else {
            return Ok(false);
        };
        let s = &self.active[i];
        let Some(scope) = &s.job.scope else {
            return Ok(false);
        };
        self.dev.fork(s.slot, slot)?;
        self.cache
            .insert(slot, scope, s.job.visual, &s.job.tokens[..end], s.expiry);
        Ok(true)
    }

    fn prompts(&mut self, space: usize, active: bool, mixed: Option<(usize, Instant)>) -> Work {
        let mut work = Work::default();
        if space == 0 {
            return work;
        }
        let mut pending: Vec<_> = self
            .active
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.decoding() && !s.done && !s.cancelled())
            .collect();
        if pending.is_empty() {
            return work;
        }
        let schedule = pending.iter().fold(self.schedule, |schedule, (_, s)| {
            schedule.with_prompt(s.prompt, s.job.visual.is_some() || !s.job.images.is_empty())
        });
        let burst = if self.burst_enabled {
            schedule.burst(
                self.active.len(),
                space,
                pending.iter().map(|(_, s)| {
                    if s.job.action == Action::Generate
                        && self.dev.position(s.slot) == 0
                        && !s.cuts.iter().any(|&c| c > 0 && c < s.prompt)
                    {
                        s.prompt
                    } else {
                        0
                    }
                }),
                self.active
                    .iter()
                    .filter(|s| s.decoding() && !s.done && !s.cancelled())
                    .map(Session::left),
            )
        } else {
            None
        };
        if let Some((decoding, at)) = mixed
            && self.defer_prefill(decoding, at, &pending, burst)
        {
            work.deferred = true;
            return work;
        }
        let hopper = active
            && self.cfg.format == crate::weights::Format::Fp8
            && self.cfg.active_chunk.is_none();
        let vision_budget = if hopper {
            pending.first().and_then(|(_, s)| {
                self.schedule.vision_budget(
                    space,
                    pending.len(),
                    !s.job.images.is_empty(),
                    s.prompt,
                )
            })
        } else {
            None
        };
        let budget = if let Some(group) = burst {
            group.rows()
        } else if let Some(limit) = vision_budget {
            limit
        } else if hopper {
            schedule.window(space, self.dev.chunk - space)
        } else if active {
            let shortest = pending
                .iter()
                .map(|(_, s)| s.prompt - self.dev.position(s.slot))
                .min()
                .unwrap_or_default();
            active_budget(space, self.cfg.active_chunk, pending.len(), shortest)
        } else {
            space
        };
        pending.sort_by_key(|(_, s)| {
            schedule.priority(s.due, self.dev.position(s.slot), s.prompt, budget)
        });
        for &(index, s) in &pending {
            let start = self.dev.position(s.slot);
            let room = budget - work.prompt.rows;
            let limit = if hopper && vision_budget.is_none() {
                crate::policy::hopper_budget(room, start, s.prompt)
            } else {
                room
            };
            let end = if burst.is_some() {
                // Every candidate is a complete prompt of the same width.
                Some(s.prompt)
            } else {
                schedule.piece(
                    start,
                    s.prompt,
                    limit,
                    s.cuts.iter().copied().find(|&cut| cut > start),
                    work.prompt.rows,
                )
            };
            let Some(end) = end else {
                continue;
            };
            let solo = start == end || !s.job.images.is_empty() || end > 2048;
            if solo && !work.pieces.is_empty() {
                continue;
            }
            if mixed.is_some() && (start == end || (start == 0 && !s.job.images.is_empty())) {
                break;
            }
            let output = if end == s.prompt {
                s.output()
            } else {
                Output::None
            };
            let save = s.job.cache_write && self.cfg.prefixes > 0 && s.cuts.contains(&end);
            work.pieces.push(Piece {
                index,
                start,
                end,
                save,
                output,
            });
            work.output = Some(work.output.unwrap_or(Output::None).max(output));
            work.prompt.rows += end - start;
            work.prompt.count += 1;
            work.prompt.emit |= output != Output::None;
            work.prompt.save |= save;
            work.prompt.feed |= s.feed(end);
            if solo || work.prompt.rows == budget {
                break;
            }
        }
        #[cfg(target_os = "linux")]
        if schedule.prefetch_ple(self.active.len(), work.prompt.rows) {
            self.dev.stage_ple(work.remaining(pending).map_while(|s| {
                (s.job.action == Action::Generate
                    && !s.cancelled()
                    && s.cached == 0
                    && s.prompt <= 1024
                    && s.cuts.iter().all(|&c| c == 0 || c >= s.prompt))
                .then_some((s.slot, &s.job.tokens[..s.prompt]))
            }));
        }
        work
    }

    fn observe_dispatch(&self, work: &Work, at: Instant) {
        for p in &work.pieces {
            let s = &self.active[p.index];
            self.metrics.engine.dispatch(
                p.start == s.cached,
                at.saturating_duration_since(s.runnable_at),
            );
        }
    }

    fn append_prompts(
        &mut self,
        work: &Work,
        rows: &mut Vec<crate::cache::Row>,
        out: Output,
    ) -> Result<()> {
        for piece in &work.pieces {
            let s = &self.active[piece.index];
            for j in piece.start..piece.end {
                rows.push(s.row(j)?);
            }
            if work.prompt.emit && out == Output::Ranked {
                if piece.output == Output::None {
                    self.dev.rules.unmasked(1.0, 1);
                } else {
                    s.rules(&mut self.dev, 0, 0, &self.vocab);
                }
            }
        }
        Ok(())
    }

    fn finish_prompts(&mut self, work: &Work, out: Output, first: usize) -> Result<(usize, bool)> {
        // The entire dispatch uses the most expressive requested readout.
        // Count physical output rows, including unchecked proposals.
        let rows = first
            + if work.prompt.emit {
                work.prompt.count
            } else {
                0
            };
        let engine = &self.metrics.engine;
        match out {
            Output::None => {}
            Output::Greedy => engine.greedy(rows),
            Output::Ranked => engine.ranked(rows),
            Output::Logits => engine.logits(rows),
        }
        let mut emitted = 0;
        let mut snapshot = false;
        let saves = crate::policy::snapshot_mask(
            self.cfg.prefixes,
            work.pieces.iter().map(|p| {
                let s = &self.active[p.index];
                (
                    p.save
                        && s.job.cache_write
                        && !s.cancelled()
                        && s.expiry.is_none_or(|t| t > Instant::now()),
                    s.job.action == Action::Prewarm,
                )
            }),
        );
        for (row, piece) in work.pieces.iter().enumerate() {
            snapshot |= self.complete_prompt(
                piece.index,
                piece.end,
                (saves >> row) & 1 != 0,
                out,
                first + row,
            )?;
            let s = &self.active[piece.index];
            emitted += s.job.tokens.len() - s.prompt;
        }
        Ok((emitted, snapshot))
    }

    fn prefill(&mut self) -> Result<()> {
        let decoding = self.active.iter().any(|s| s.decoding() && !s.done);
        let work = self.prompts(self.dev.chunk, decoding, None);
        let Some(first) = work.pieces.first() else {
            return Ok(());
        };
        let s = &self.active[first.index];
        let at = Instant::now();
        let out = work.output.unwrap();
        self.observe_dispatch(&work, at);
        if first.start == 0 {
            for frames in crate::resize::batches(
                &s.job.images,
                self.cfg.format == crate::weights::Format::Fp8,
            ) {
                if s.cancelled() {
                    return Ok(());
                }
                let encode_at = Instant::now();
                self.dev.encode_images(frames)?;
                self.metrics
                    .engine
                    .encoded(frames.len(), encode_at.elapsed());
            }
        }
        let mut rows = Vec::with_capacity(work.prompt.rows);
        self.append_prompts(&work, &mut rows, out)?;
        if rows.is_empty() {
            self.dev
                .replay(self.active[first.index].row(first.end - 1)?, out)?;
        } else if work.prompt.count > 1 {
            self.dev.pack(&rows, out, work.prompt)?;
        } else {
            if self.cfg.timings && rows.len() >= 256 {
                eprintln!("{}", serde_json::json!({"prefill_begin_rows":rows.len()}));
            }
            let session = &self.active[first.index];
            if let Some(layer) =
                self.dev
                    .prefill(&rows, out, work.prompt.feed, work.prompt.save, &|_| {
                        session.cancelled()
                    })?
            {
                if self.cfg.timings {
                    eprintln!(
                        "{}",
                        serde_json::json!({"cancelled_at_layer":layer, "elapsed_us":at.elapsed().as_micros()})
                    );
                }
                return Ok(());
            }
        }
        let (emitted, snapshot) = self.finish_prompts(&work, out, 0)?;
        let ple = self.dev.last_ple;
        self.metrics
            .engine
            .step(0, work.prompt.rows, at.elapsed(), ple);
        if self.cfg.timings {
            eprintln!(
                "{}",
                serde_json::json!({
                    "prefill": work.prompt.rows, "packed":work.prompt.count, "segments":work.pieces.iter().map(|p| (p.start,p.end)).collect::<Vec<_>>(),
                    "elapsed_us": at.elapsed().as_micros(), "emitted": emitted,
                    "active": decoding, "snapshot":snapshot, "ple_us":ple.map(|d|d.as_micros())
                })
            );
        }
        Ok(())
    }

    fn complete_prompt(
        &mut self,
        i: usize,
        end: usize,
        save: bool,
        out: Output,
        row: usize,
    ) -> Result<bool> {
        let snap = save && self.snapshot(i, end)?;
        let s = &mut self.active[i];
        s.due = self.clock + 1;
        if end < s.prompt {
            s.runnable_at = Instant::now();
        }
        if end == s.prompt && !s.job.images.is_empty() {
            self.dev.clear_images()?;
            s.job.clear_images();
        }
        if end == s.prompt && !s.cancelled() {
            if s.job.action == Action::Prewarm {
                if snap {
                    s.cached = end;
                    s.finish("stop");
                } else {
                    s.fail("prefix cache full")
                }
            } else if let Err(e) =
                s.produce(&mut self.dev, out, row, None, &self.vocab, &self.tokenizer)
            {
                s.fail(&e.to_string())
            }
        }
        Ok(snap)
    }

    fn defer_prefill(
        &self,
        decoding: usize,
        at: Instant,
        pending: &[(usize, &Session)],
        burst: Option<PromptBurst>,
    ) -> bool {
        if self.schedule == PrefillSchedule::Legacy {
            return false;
        }
        let mut due = self.clock;
        let mut oldest = at;
        for &(_, s) in pending {
            if s.job.action != Action::Generate
                || !self.schedule.can_wait(
                    self.dev.position(s.slot),
                    s.prompt,
                    s.job.visual.is_some() || !s.job.images.is_empty(),
                )
            {
                return false;
            }
            due = due.min(s.due);
            oldest = oldest.min(s.runnable_at);
        }
        let ticks = self.clock - due;
        let age = at.duration_since(oldest);
        if let Some(group) = burst {
            group.defer(ticks, age)
        } else {
            self.schedule.defer(decoding, pending.len(), ticks, age)
        }
    }

    fn decode(&mut self) -> Result<bool> {
        let group: Vec<_> = self
            .active
            .iter()
            .enumerate()
            .filter(|(_, s)| s.decoding() && !s.done && !s.cancelled())
            .map(|(i, _)| i)
            .collect();
        if group.is_empty() {
            return Ok(false);
        }
        let at = Instant::now();
        let batch = group.len();
        let first = &self.active[group[0]];
        let mut out = group
            .iter()
            .map(|&i| self.active[i].output())
            .max()
            .unwrap();
        let stochastic = group.iter().any(|&i| !self.active[i].greedy());
        let shortlist = first.shortlist && group.iter().all(|&i| self.active[i].shortlist);
        let cap = if batch * 8 > self.dev.chunk {
            0
        } else {
            let mut history = [crate::policy::Lookahead::default(); 64];
            for (h, &i) in history.iter_mut().zip(&group) {
                *h = self.active[i].lookahead;
            }
            crate::policy::depth_cap(self.cfg.steps, stochastic, &history[..batch])
        };
        let steps = crate::policy::batch_depth(
            cap,
            group.iter().map(|&i| {
                let s = &self.active[i];
                let room = if stochastic {
                    s.left().saturating_sub(1)
                } else {
                    s.max_pages() - s.job.tokens.len()
                };
                (s.left(), room)
            }),
        );
        let mut before = (0usize, 0usize);
        let mut anchors = Vec::with_capacity(batch);
        let mut t = Vec::new();
        let mut u = Vec::new();
        for &i in &group {
            let s = &mut self.active[i];
            if self.cfg.timings {
                before.0 += s.job.tokens.len();
                before.1 += s.accepted;
            }
            let start = self.dev.position(s.slot);
            ensure!(start + 1 == s.job.tokens.len(), "anchor position mismatch");
            anchors.push(s.row(start)?);
            if stochastic && steps > 0 {
                t.push(if s.greedy() {
                    0.
                } else {
                    s.job.sampling.temperature
                });
                u.extend((0..steps).map(|_| s.rng.next_f32()));
            }
        }
        let mut target_at = at;
        let mut propose_us = 0;
        let mut mask_us = 0;
        let deferred_rows;
        let work = if steps > 0 {
            self.prompts(
                self.dev.chunk - batch * (steps + 1),
                true,
                Some((batch, at)),
            )
        } else {
            Work::default()
        };
        if work.deferred {
            self.metrics.engine.deferred();
        }
        let prompt = work.prompt;
        self.observe_dispatch(&work, at);
        if let Some(o) = work.output {
            out = out.max(o);
        }
        if steps == 0 {
            if out == Output::Ranked {
                for &i in &group {
                    self.active[i].rules(&mut self.dev, 0, 0, &self.vocab);
                }
            }
            deferred_rows = self.dev.rules.pending_rows();
            self.dev.step(&anchors, 1, out, true)?;
        } else {
            let proposed = self.cfg.timings.then(Instant::now);
            self.dev.propose(
                &anchors,
                steps,
                shortlist,
                stochastic.then_some((&t[..], &u[..])),
            )?;
            if let Some(start) = proposed {
                propose_us = start.elapsed().as_micros();
            }
            let mut rows = Vec::with_capacity(batch * (steps + 1) + prompt.rows);
            for (b, &i) in group.iter().enumerate() {
                let s = &mut self.active[i];
                let n = s.job.tokens.len();
                s.job
                    .tokens
                    .extend_from_slice(&self.dev.proposals.tokens[b * steps..(b + 1) * steps]);
                rows.push(anchors[b]);
                for j in n..n + steps {
                    rows.push(s.row(j)?);
                }
                s.job.tokens[n..].zeroize();
                s.job.tokens.truncate(n);
                if out == Output::Ranked {
                    let start = self.cfg.timings.then(Instant::now);
                    s.rules(&mut self.dev, b, steps, &self.vocab);
                    if let Some(start) = start {
                        mask_us += start.elapsed().as_micros();
                    }
                }
                s.drafted += steps;
            }
            self.append_prompts(&work, &mut rows, out)?;
            deferred_rows = self.dev.rules.pending_rows();
            target_at = Instant::now();
            self.dev
                .verify_with_prefill(&rows, steps + 1, out, prompt)?;
        }
        let sample_at = Instant::now();
        let mut take = vec![1; batch];
        for (b, &i) in group.iter().enumerate() {
            let s = &mut self.active[i];
            let prior = s.accepted;
            for j in 0..=steps {
                let row = b * (steps + 1) + j;
                match s.produce(
                    &mut self.dev,
                    out,
                    row,
                    (j < steps).then_some(b * steps + j),
                    &self.vocab,
                    &self.tokenizer,
                ) {
                    Ok(true) => take[b] += 1,
                    Ok(false) => break,
                    Err(e) => {
                        s.fail(&e.to_string());
                        break;
                    }
                }
            }
            s.lookahead.observe(steps, s.accepted - prior);
        }
        let commit_at = Instant::now();
        self.metrics.engine.sampled(commit_at - sample_at);
        if steps > 0 {
            self.dev.commit(&take)?;
        }
        let (extra, _) = self.finish_prompts(&work, out, batch * (steps + 1))?;
        let ple = self.dev.last_ple;
        self.metrics
            .engine
            .step(batch, prompt.rows, at.elapsed(), ple);
        if self.cfg.timings {
            let end = Instant::now();
            let after = group.iter().fold((0usize, 0usize), |(n, a), &i| {
                let s = &self.active[i];
                (n + s.job.tokens.len(), a + s.accepted)
            });
            eprintln!(
                "{}",
                serde_json::json!({
                    "batch":batch, "mixed_rows":prompt.rows, "mixed_output":prompt.emit,"packed":prompt.count, "segments":work.pieces.iter().map(|p| (p.start,p.end)).collect::<Vec<_>>(), "drafted":batch*steps, "shortlist":shortlist, "stochastic":stochastic,
                    "accepted":after.1-before.1, "emitted":after.0-before.0+extra,
                    "draft_us":(target_at-at).as_micros(),
                    "propose_us":propose_us,"mask_us":mask_us,"deferred_rows":deferred_rows,
                    "target_us":(sample_at-target_at).as_micros(), "ple_us":ple.map(|d|d.as_micros()),
                    "sample_us":(commit_at-sample_at).as_micros(),
                    "commit_us":(end-commit_at).as_micros(),
                    "elapsed_us":(end-at).as_micros()
                })
            );
        }
        // A deliberate decode-only step must not trigger a second prefill
        // in run(). Non-speculative and ineligible requests keep that path.
        Ok(work.deferred || prompt.count > 0)
    }

    pub(crate) fn restore(&mut self, v: &mut crate::resume::Vault) -> Result<usize> {
        v.load(&mut self.cache, &mut self.dev)
    }
    pub(crate) fn save(&mut self, v: &crate::resume::Vault) -> Result<usize> {
        v.store(&self.cache, &mut self.dev)
    }

    pub async fn run(&mut self, mut rx: mpsc::Receiver<Job>) -> Result<()> {
        let mut reuse = MappingReuse::new(
            self.schedule,
            self.dev.h20_large_batch(),
            std::env::var("PERENCE_H20_REUSE").ok().as_deref(),
        );
        loop {
            self.metrics.progress.busy_at(Instant::now());
            self.reap()?;
            if self.active.is_empty() && self.waiting.is_empty() {
                if let Some(hold) = reuse.update(0, !rx.is_empty()) {
                    self.dev.keep_busy(hold)?;
                }
                self.observe_state();
                self.metrics.progress.idle();
                let job = if let Some(t) = self.cache.next_expiry() {
                    tokio::select! { j=rx.recv()=>j,_=tokio::time::sleep_until(t.into())=>continue }
                } else {
                    rx.recv().await
                };
                if let Some(job) = job {
                    self.metrics.progress.busy_at(Instant::now());
                    self.receive(job)?;
                } else {
                    return Ok(());
                }
            }
            let gather = Instant::now();
            while self.waiting.len() < self.cfg.slots * 4 {
                if let Ok(job) = rx.try_recv() {
                    self.receive(job)?;
                } else if crate::policy::gather_more(
                    self.active.len(),
                    self.waiting.len(),
                    self.cfg.slots,
                    rx.max_capacity() - rx.capacity(),
                    gather.elapsed().as_micros(),
                ) {
                    std::thread::sleep(std::time::Duration::from_micros(32));
                } else {
                    break;
                }
            }
            self.admit()?;
            // Reclamation only runs at the empty-queue boundary above.
            if let Some(hold) = reuse.update(self.active.len(), true) {
                self.dev.keep_busy(hold)?;
            }
            self.observe_state();
            if !self.decode()? {
                self.prefill()?;
            }
            self.clock += 1;
            tokio::task::yield_now().await;
        }
    }
}
