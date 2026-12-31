//! Transport leases start with accept and end when HTTP closes or upgrades.
//! WebSocket upgrades have an independent session lease.
use super::{Metrics, counter, gauge};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering::Relaxed},
};

#[derive(Default)]
pub(crate) struct Transport {
    active: AtomicU64,
    refused: AtomicU64,
    expired: AtomicU64,
    stalled: AtomicU64,
    errors: AtomicU64,
}

pub(crate) struct HttpLease(Arc<Metrics>);

impl Drop for HttpLease {
    fn drop(&mut self) {
        self.0.transport.active.fetch_sub(1, Relaxed);
    }
}

impl Metrics {
    pub(crate) fn open_http(self: &Arc<Self>, limit: usize) -> Option<HttpLease> {
        if !super::reserve(&self.transport.active, limit) {
            self.transport.refused.fetch_add(1, Relaxed);
            return None;
        }
        Some(HttpLease(self.clone()))
    }
}

impl Transport {
    pub(crate) fn blocked(&self) {
        self.stalled.fetch_add(1, Relaxed);
    }
    pub(crate) fn header_timeout(&self) {
        self.expired.fetch_add(1, Relaxed);
    }
    pub(crate) fn error(&self) {
        self.errors.fetch_add(1, Relaxed);
    }

    pub(crate) fn render(&self, t: &mut String, limit: usize) {
        gauge(
            t,
            "http_connections",
            "HTTP connections including keep-alive, excluding upgraded sockets.",
            self.active.load(Relaxed),
        );
        gauge(
            t,
            "max_http_connections",
            "HTTP connection limit before upgrades.",
            limit as u64,
        );
        for (name, help, value) in [
            (
                "http_rejections_total",
                "Connections closed before parsing because the HTTP pool was full.",
                &self.refused,
            ),
            (
                "http_header_timeouts_total",
                "Connections expired during header read, including idle keep-alive.",
                &self.expired,
            ),
            (
                "http_write_timeouts_total",
                "Transport writes without progress before the socket deadline, including upgrades.",
                &self.stalled,
            ),
            (
                "http_connection_errors_total",
                "HTTP protocol and I/O errors, including disconnects and write timeouts.",
                &self.errors,
            ),
        ] {
            counter(t, name, help, value);
        }
    }
}
