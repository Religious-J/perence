use crate::cache::PAGE;
use std::time::Instant;

use anyhow::{Result, ensure};
use qwen4_server::{
    qwen4_chat::compute_mrope_positions, qwen4_sampler::TokenDistribution,
    qwen4_tokenizer::IMAGE_PAD_ID,
};
use zeroize::{Zeroize, Zeroizing};

struct Snapshot {
    scope: String,
    visual: Option<[u8; 32]>,
    ids: Zeroizing<Vec<i32>>,
    expiry: Option<Instant>,
    used: u64,
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        self.scope.zeroize();
        self.visual.zeroize();
    }
}

#[cfg(any(test, feature = "native"))]
pub(crate) struct Retained<'a> {
    pub slot: usize,
    pub scope: &'a str,
    pub ids: &'a [i32],
    pub expires: Instant,
}

pub struct Prefixes {
    entries: Vec<Option<Snapshot>>,
    base: usize,
    step: u64,
}

#[derive(Default)]
pub struct Match {
    pub hit: Option<(usize, usize)>,
    pub common: usize,
}

impl Prefixes {
    pub fn new(base: usize, count: usize) -> Self {
        Self {
            entries: (0..count).map(|_| None).collect(),
            base,
            step: 0,
        }
    }

    #[cfg(any(test, feature = "native"))]
    pub(crate) fn resumable(&self, now: Instant) -> Vec<Retained<'_>> {
        let mut items = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, entry)| {
                let e = entry.as_ref()?;
                let expires = e.expiry?;
                (expires > now
                    && e.visual.is_none()
                    && !e.ids.is_empty()
                    && e.ids.len().is_multiple_of(64))
                .then_some((
                    e.used,
                    Retained {
                        slot: i + self.base,
                        scope: &e.scope,
                        ids: &e.ids,
                        expires,
                    },
                ))
            })
            .collect::<Vec<_>>();
        items.sort_unstable_by_key(|(used, _)| std::cmp::Reverse(*used));
        items.into_iter().map(|(_, item)| item).collect()
    }

    pub fn slot(&self) -> Option<usize> {
        self.entries
            .iter()
            .position(Option::is_none)
            .map(|n| self.base + n)
    }

    pub fn insert(
        &mut self,
        slot: usize,
        scope: &str,
        visual: Option<[u8; 32]>,
        ids: &[i32],
        expiry: Option<Instant>,
    ) {
        self.step += 1;
        self.entries[slot - self.base] = Some(Snapshot {
            scope: scope.to_owned(),
            visual,
            ids: Zeroizing::new(ids.to_vec()),
            expiry,
            used: self.step,
        });
    }

    pub fn probe(
        &mut self,
        scope: &str,
        visual: Option<[u8; 32]>,
        ids: &[i32],
        now: Instant,
    ) -> Match {
        let mut found = Match::default();
        for (n, entry) in self.entries.iter().enumerate() {
            let Some(entry) = entry else { continue };
            if scope != entry.scope
                || visual != entry.visual
                || entry.expiry.is_some_and(|t| t <= now)
            {
                continue;
            }
            let common = entry
                .ids
                .iter()
                .zip(ids)
                .take_while(|(a, b)| a == b)
                .count();
            found.common = found.common.max(common);
            if common == entry.ids.len() && found.hit.is_none_or(|(_, len)| len < common) {
                found.hit = Some((n + self.base, common));
            }
        }
        if let Some((slot, _)) = found.hit {
            self.step += 1;
            self.entries[slot - self.base].as_mut().unwrap().used = self.step;
        }
        found
    }

    pub fn evict(&mut self) -> Option<usize> {
        let n = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| e.as_ref().map(|s| (i, s.used)))
            .min_by_key(|&(_, v)| v)?
            .0;
        self.entries[n] = None;
        Some(n + self.base)
    }

    fn remove(&mut self, test: impl Fn(&Snapshot) -> bool) -> Vec<usize> {
        self.entries
            .iter_mut()
            .enumerate()
            .filter_map(|(i, e)| {
                if e.as_ref().is_some_and(&test) {
                    *e = None;
                    Some(i + self.base)
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn expire(&mut self, now: Instant) -> Vec<usize> {
        self.remove(|s| s.expiry.is_some_and(|t| t <= now))
    }

    pub fn next_expiry(&self) -> Option<Instant> {
        self.entries.iter().flatten().filter_map(|s| s.expiry).min()
    }

    pub fn delete(&mut self, scope: &str) -> Vec<usize> {
        self.remove(|s| s.scope == scope)
    }
}

pub fn intermediate(cached: usize, common: usize, end: usize) -> Option<usize> {
    if common >= end {
        return None;
    }
    if common > cached && (common >= PAGE || (end <= 2 * PAGE && common - cached >= 16)) {
        Some(common)
    } else if cached == 0 && end > 2 * PAGE {
        Some((end - 32) / 16 * 16)
    } else {
        None
    }
}

pub fn hopper_intermediate(cached: usize, common: usize, end: usize) -> Option<usize> {
    let cut = intermediate(cached, common, end)?;
    if end <= 2048 {
        return Some(cut);
    }
    let aligned = cut.min(end - 32) / 64 * 64;
    (aligned > cached).then_some(aligned)
}

pub fn snapshot_mask<I>(capacity: usize, entries: I) -> u64
where
    I: IntoIterator<Item = (bool, bool)>,
    I::IntoIter: DoubleEndedIterator + ExactSizeIterator,
{
    if capacity == 0 {
        return 0;
    }
    let mut rows = 0;
    let mut newer = 0;
    for (i, (save, prewarm)) in entries.into_iter().enumerate().rev() {
        if save && (prewarm || newer < capacity) {
            rows |= 1 << i;
            newer += 1;
        }
    }
    rows
}

pub fn gather_more(
    active: usize,
    ready: usize,
    slots: usize,
    preparing: usize,
    elapsed_us: u128,
) -> bool {
    active == 0 && ready > 0 && ready < slots && preparing > 0 && elapsed_us < 1500
}

pub fn active_budget(
    available: usize,
    fixed: Option<usize>,
    pending: usize,
    shortest: usize,
) -> usize {
    let rows = match pending {
        0 => return 0,
        1 if shortest <= 128 => shortest.max(1),
        1 => 48,
        _ if shortest > 512 => 48,
        8.. => 768,
        _ => 256,
    };
    fixed.unwrap_or(rows).min(available)
}

pub fn hopper_window(available: usize, verifying: usize) -> usize {
    available.min(1024usize.saturating_sub(verifying))
}

pub fn hopper_budget(available: usize, start: usize, prompt: usize) -> usize {
    let limit = if prompt > 2048 {
        128.min(prompt.saturating_sub(start))
    } else {
        1024
    };
    available.min(limit)
}

/// The H20 pack limit applies to *remaining* space, after reserving the
/// verifier rows. The legacy scheduler counts verifier rows against 1024.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillSchedule {
    Legacy,
    H20,
}

const H20_BUSY: usize = 24;

/// A transition only changes how long scrubbed backing may stay mapped.
/// The last active request and the admission queue must both drain to trim.
pub struct MappingReuse {
    enabled: bool,
    holding: bool,
}

impl MappingReuse {
    pub fn new(policy: PrefillSchedule, supported: bool, flag: Option<&str>) -> Self {
        Self {
            enabled: supported && policy == PrefillSchedule::H20 && flag.is_none_or(|s| s == "1"),
            holding: false,
        }
    }

    pub fn update(&mut self, active: usize, queued: bool) -> Option<bool> {
        let hold = self.enabled && (active >= H20_BUSY || self.holding && (active > 0 || queued));
        if hold == self.holding {
            return None;
        }
        self.holding = hold;
        Some(hold)
    }
}

/// Shorten the delay without increasing the maximum prompt rows by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptWindow {
    Disabled,
    Bounded,
    Expanded,
}

/// A whole, uniform group admitted after reserving the verifier rows.
/// The same decision controls both the decode-only wait and the row limit.
#[derive(Clone, Copy, Debug)]
pub struct PromptBurst {
    width: usize,
    count: usize,
    capacity: usize,
    finishing: bool,
}

impl PromptBurst {
    pub fn rows(self) -> usize {
        self.width * self.count.min(self.capacity)
    }

    /// Never sleep the GPU to coalesce. Only defer while it has decode work.
    pub fn defer(self, ticks: usize, age: std::time::Duration) -> bool {
        let ms = if self.finishing {
            160
        } else if self.count < self.capacity {
            40
        } else {
            0
        };
        ticks < 24 && age < std::time::Duration::from_millis(ms)
    }
}

impl PrefillSchedule {
    pub fn prefetch_ple(self, active: usize, rows: usize) -> bool {
        self == Self::H20 && active >= H20_BUSY && rows >= 1024
    }

    /// With no draft, decode and prefill run in separate passes. A larger
    /// refill can bunch up completions and delay the next wave of prompts.
    pub fn prompt_window(
        self,
        supported: bool,
        draft: Option<usize>,
        flag: Option<&std::ffi::OsStr>,
    ) -> PromptWindow {
        if self != Self::H20 || !supported {
            return PromptWindow::Disabled;
        }
        match flag {
            Some(s) if s == "1" => PromptWindow::Expanded,
            None if draft != Some(0) => PromptWindow::Bounded,
            _ => PromptWindow::Disabled,
        }
    }

    pub fn select(automatic: bool, fp8: bool, sms: i32, fixed: Option<usize>) -> Self {
        if automatic && fp8 && sms == 78 && fixed.is_none() {
            Self::H20
        } else {
            Self::Legacy
        }
    }

    /// A shorter request can use a free slot during a brief KV shortage.
    /// Once an earlier request has waited half a second, stop admitting
    /// behind it until enough pages become available or it is cancelled.
    pub fn hold_for_kv(self, age: std::time::Duration) -> bool {
        self == Self::H20 && age >= std::time::Duration::from_millis(500)
    }

    /// The scan temporarily appends blocked jobs to the tail. If another
    /// job used the last slot, put those skipped jobs before unvisited work.
    pub fn restore_waiters<T>(self, queue: &mut std::collections::VecDeque<T>, skipped: usize) {
        if self == Self::H20 && skipped > 0 {
            queue.rotate_right(skipped);
        }
    }

    /// A 1024-row window already fits two short prompts. Increasing it
    /// changes the HC reduction tree and KV tiling without helping a long
    /// prompt finish. Keep the smaller window for a whole such dispatch.
    pub fn with_prompt(self, prompt: usize, visual: bool) -> Self {
        if visual || prompt <= 512 {
            Self::Legacy
        } else {
            self
        }
    }

    /// One image sequence owns the visual workspace until its prompt
    /// finishes. Bound the chunk after reserving the decode rows.
    pub fn vision_budget(
        self,
        available: usize,
        pending: usize,
        images: bool,
        prompt: usize,
    ) -> Option<usize> {
        (self == Self::H20 && pending == 1 && images && (513..=4096).contains(&prompt))
            .then_some(available.min(1024))
    }

    pub fn window(self, available: usize, verifying: usize) -> usize {
        match self {
            Self::H20 => available.min(2048),
            Self::Legacy => hopper_window(available, verifying),
        }
    }

    /// Keep the original policy for heterogeneous queues and partial
    /// prompts. The caller reports an ineligible sequence as a zero width.
    pub fn burst(
        self,
        window: PromptWindow,
        active: usize,
        available: usize,
        widths: impl IntoIterator<Item = usize>,
        remaining: impl IntoIterator<Item = usize>,
    ) -> Option<PromptBurst> {
        if self != Self::H20
            || active < H20_BUSY
            || available < 2048
            || window == PromptWindow::Disabled
        {
            return None;
        }
        let mut widths = widths.into_iter();
        let width = widths.next()?;
        if !(513..=1024).contains(&width) || !width.is_multiple_of(16) {
            return None;
        }
        let mut count = 1;
        for w in widths {
            if w != width {
                return None;
            }
            count += 1;
        }
        // Keep the previous packing limit. Wait briefly for an incomplete
        // group, but never hold up a full group behind finishing decoders.
        if window == PromptWindow::Bounded {
            return Some(PromptBurst {
                width,
                count,
                capacity: self.window(available, 0) / width,
                finishing: false,
            });
        }
        if available < 3 * width {
            return None;
        }
        // Only the first dispatch has no streamed tokens to delay. Reduce
        // the window again while any decoder is close to its token limit.
        let (limit, finishing) = match remaining.into_iter().min() {
            None => (4, false),
            Some(0..=12) => (2, true),
            Some(_) => (3, false),
        };
        let capacity = (available / width).min(limit);
        Some(PromptBurst {
            width,
            count,
            capacity,
            finishing,
        })
    }

    pub fn piece(
        self,
        start: usize,
        end: usize,
        budget: usize,
        cut: Option<usize>,
        packed: usize,
    ) -> Option<usize> {
        let limit = if self == Self::H20 { 2048 } else { 1024 };
        let next = prefill_end(start, end, budget, cut);
        (packed == 0
            || ((next == end || Some(next) == cut) && packed.saturating_add(next - start) <= limit))
            .then_some(next)
    }

    pub fn priority(self, due: usize, start: usize, end: usize, budget: usize) -> (usize, bool) {
        let left = end - start;
        // A two-tick advantage closes a small fragment that would otherwise
        // sit behind every fresh prompt. Older work still wins over new tails.
        let finish = self == Self::H20 && start > 0 && end <= 2048 && left <= budget.min(1024);
        let due = if finish {
            due.saturating_sub(2)
        } else if left > budget {
            due.saturating_add(2)
        } else {
            due
        };
        (due, !finish)
    }

    pub fn can_wait(self, start: usize, end: usize, visual: bool) -> bool {
        self.with_prompt(end, visual) == Self::H20 && start == 0 && end <= 2048
    }

    /// Defer a small burst by one decode step. A full pack, an old request,
    /// or a slow GPU ends the deferral even under continuous arrivals.
    pub fn defer(
        self,
        decoding: usize,
        pending: usize,
        ticks: usize,
        age: std::time::Duration,
    ) -> bool {
        self == Self::H20
            && decoding >= 16
            && (1..24).contains(&pending)
            && ticks < 24
            && age < std::time::Duration::from_millis(400)
    }
}

pub fn next_piece(
    start: usize,
    end: usize,
    budget: usize,
    cut: Option<usize>,
    packed: usize,
) -> Option<usize> {
    PrefillSchedule::Legacy.piece(start, end, budget, cut, packed)
}

pub fn prefill_end(start: usize, end: usize, chunk: usize, cut: Option<usize>) -> usize {
    end.min(start + chunk)
        .min(cut.filter(|&x| x > start).unwrap_or(end))
}

#[derive(Clone, Copy)]
pub struct Proposal<'a> {
    pub token: i32,
    pub ids: &'a [i32],
    pub probs: &'a [f32],
}

pub fn decide(
    dist: &TokenDistribution,
    q: Proposal<'_>,
    accept: f32,
    residual: f32,
) -> Result<(i32, bool)> {
    ensure!(
        q.ids.len() == q.probs.len()
            && q.probs.iter().all(|&x| (0.0..=1.0).contains(&x))
            && (q.probs.iter().sum::<f32>() - 1.0).abs() < 1.0e-4,
        "invalid draft distribution"
    );
    let prob = |id| {
        q.ids
            .iter()
            .position(|&x| x == id)
            .map_or(0.0, |n| q.probs[n])
    };
    let draft = prob(q.token);
    ensure!(
        draft > 0. && !dist.entries.is_empty(),
        "invalid draft token or target distribution"
    );
    if accept * draft < dist.prob(q.token) {
        Ok((q.token, true))
    } else {
        Ok((dist.sample_residual(prob, residual), false))
    }
}

#[derive(Clone, Copy)]
pub struct Lookahead(u8);

impl Default for Lookahead {
    fn default() -> Self {
        Self(0x24)
    }
}

impl Lookahead {
    pub fn observe(&mut self, depth: usize, admitted: usize) {
        if depth >= 3 {
            self.0 = (self.0 << 1) | u8::from(admitted >= 3);
        }
    }
}

pub fn depth_cap(fixed: Option<usize>, stochastic: bool, recent: &[Lookahead]) -> usize {
    if let Some(cap) = fixed {
        return cap;
    }
    if stochastic {
        return 7;
    }
    let hits: usize = recent.iter().map(|h| h.0.count_ones() as usize).sum();
    let threshold = if recent.len() == 1 {
        2
    } else {
        4 * recent.len()
    };
    if hits >= threshold { 7 } else { 3 }
}

pub fn batch_depth(cap: usize, slots: impl IntoIterator<Item = (usize, usize)>) -> usize {
    let mut room = cap;
    let mut required = 0;
    for (remaining, spare) in slots {
        room = room.min(spare);
        required = required.max(remaining.saturating_sub(1));
    }
    required.min(room)
}

pub fn vision_positions(
    tokens: &[i32],
    grids: &[(usize, usize, usize)],
) -> Result<Vec<(i32, i32, i32)>> {
    let mut i = 0;
    let mut count = 0;
    for &(t, h, w) in grids {
        ensure!(
            t == 1
                && (2..=4096).contains(&h)
                && (2..=4096).contains(&w)
                && h % 2 == 0
                && w % 2 == 0
                && h * w <= 4096,
            "invalid image grid"
        );
        while i < tokens.len() && tokens[i] != IMAGE_PAD_ID {
            i += 1
        }
        count += h * w / 4;
        ensure!(count <= 8192, "image buffer exhausted");
        let end = i + h * w / 4;
        ensure!(
            end <= tokens.len() && tokens[i..end].iter().all(|&x| x == IMAGE_PAD_ID),
            "invalid patch token count"
        );
        i = end;
    }
    ensure!(!tokens[i..].contains(&IMAGE_PAD_ID), "excess image tokens");
    let (t, h, w) = compute_mrope_positions(tokens, grids, IMAGE_PAD_ID, 2);
    let mut k = 0;
    Ok((0..tokens.len())
        .map(|i| {
            let id = if tokens[i] == IMAGE_PAD_ID {
                k += 1;
                k - 1
            } else {
                -1
            };
            (t[i], ((h[i] - t[i]) << 16) | (w[i] - t[i]), id)
        })
        .collect())
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Ranked {
    pub ids: [i32; 32],
    pub scores: [f32; 32],
}

impl Ranked {
    pub fn distribution(
        &self,
        sampler: &qwen4_server::qwen4_sampler::TokenSampler,
        params: &qwen4_server::qwen4_sampler::SamplingParams,
    ) -> Result<TokenDistribution> {
        ensure!(self.scores[0].is_finite(), "no finite next token");
        if params.top_k == 1 || params.temperature <= 1e-6 {
            return Ok(TokenDistribution {
                entries: vec![(self.ids[0], 1.)],
            });
        }
        ensure!((1..=32).contains(&params.top_k), "invalid ranked width");
        let rounded = qwen4_server::qwen4_sampler::SamplingParams {
            temperature: 1.0,
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            ..Default::default()
        };
        let mut dist = sampler.build_distribution(&self.scores, &rounded, &[]);
        for (id, _) in &mut dist.entries {
            *id = self.ids[*id as usize];
        }
        Ok(dist)
    }
}
