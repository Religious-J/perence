use super::{Metrics, Operation, Outcome};
use std::{
    sync::atomic::{
        AtomicBool, AtomicU64,
        Ordering::{Relaxed, SeqCst},
    },
    time::{Duration, Instant},
};
use tokio::sync::Notify;

/// Use a process-local monotonic clock. A ticket value of zero means the
/// worker is sleeping on its input channel, however long the service is idle.
pub(crate) struct Progress {
    start: Instant,
    ticket: AtomicU64,
    draining: AtomicBool,
    wake: Notify,
}

impl Default for Progress {
    fn default() -> Self {
        Self::new(Instant::now())
    }
}

impl Progress {
    pub(crate) fn new(start: Instant) -> Self {
        Self {
            start,
            ticket: AtomicU64::new(0),
            draining: AtomicBool::new(false),
            wake: Notify::new(),
        }
    }

    #[cfg(any(test, feature = "native"))]
    pub(crate) fn busy_at(&self, at: Instant) {
        let us = at.duration_since(self.start).as_micros() as u64;
        self.ticket.store(us + 1, Relaxed);
    }

    #[cfg(any(test, feature = "native"))]
    pub(crate) fn idle(&self) {
        self.ticket.store(0, Relaxed);
    }

    pub(crate) fn busy_for(&self) -> Duration {
        match self.ticket.load(Relaxed) {
            0 => Duration::ZERO,
            n => self
                .start
                .elapsed()
                .saturating_sub(Duration::from_micros(n - 1)),
        }
    }
}

impl Metrics {
    pub(crate) fn is_draining(&self) -> bool {
        self.progress.draining.load(SeqCst)
    }

    #[cfg(any(test, feature = "native"))]
    pub(crate) fn begin_drain(&self) {
        self.progress.draining.store(true, SeqCst);
        self.progress.wake.notify_waiters();
    }

    pub(crate) async fn draining(&self) {
        loop {
            let changed = self.progress.wake.notified();
            if self.is_draining() {
                return;
            }
            changed.await;
        }
    }

    pub(crate) async fn drained(&self) {
        self.draining().await;
        loop {
            let changed = self.progress.wake.notified();
            if self.in_flight.load(SeqCst) == 0 {
                return;
            }
            changed.await;
        }
    }

    pub(super) fn release(&self) {
        if self.in_flight.fetch_sub(1, SeqCst) == 1 && self.is_draining() {
            self.progress.wake.notify_waiters();
        }
    }

    pub(crate) fn unavailable(&self, op: Operation) {
        self.outcomes[op as usize][Outcome::Unavailable as usize].fetch_add(1, Relaxed);
    }
}
