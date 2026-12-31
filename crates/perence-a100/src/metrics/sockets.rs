//! Upgrade leases are independent of inference admission. A single socket
//! may be idle or submit many operations over its lifetime.
use super::{counter, gauge};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering::Relaxed},
};

#[derive(Default)]
pub(crate) struct Sockets {
    open: AtomicU64,
    rejected: AtomicU64,
    expired: AtomicU64,
    overflow: AtomicU64,
    blocked: AtomicU64,
}

pub(crate) struct Connection(Arc<Sockets>);

impl Drop for Connection {
    fn drop(&mut self) {
        self.0.open.fetch_sub(1, Relaxed);
    }
}

impl Sockets {
    pub(crate) fn acquire(self: &Arc<Self>, limit: usize) -> Option<Connection> {
        if !super::reserve(&self.open, limit) {
            self.rejected.fetch_add(1, Relaxed);
            return None;
        }
        Some(Connection(self.clone()))
    }

    pub(crate) fn expired(&self) {
        self.expired.fetch_add(1, Relaxed);
    }

    pub(crate) fn overflow(&self) {
        self.overflow.fetch_add(1, Relaxed);
    }

    pub(crate) fn blocked(&self) {
        self.blocked.fetch_add(1, Relaxed);
    }

    pub(crate) fn render(&self, t: &mut String, limit: usize) {
        gauge(
            t,
            "websocket_connections",
            "Realtime upgrades and open connections.",
            self.open.load(Relaxed),
        );
        gauge(
            t,
            "max_websockets",
            "Limit for concurrent realtime connections.",
            limit as u64,
        );
        for (name, help, n) in [
            (
                "websocket_rejections_total",
                "Realtime upgrades refused at the connection limit.",
                &self.rejected,
            ),
            (
                "websocket_idle_timeouts_total",
                "Idle realtime connections expired.",
                &self.expired,
            ),
            (
                "websocket_session_limits_total",
                "Realtime sessions terminated after exceeding retained state limits.",
                &self.overflow,
            ),
            (
                "websocket_write_timeouts_total",
                "Realtime writes that exceeded their deadline.",
                &self.blocked,
            ),
        ] {
            counter(t, name, help, n);
        }
    }
}
