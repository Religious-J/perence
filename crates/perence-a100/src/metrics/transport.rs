//! One transport lease per accepted connection, up to descriptor close.
//! A WebSocket keeps the lease and also needs a realtime session slot.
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
    body_bytes: AtomicU64,
    body_refused: AtomicU64,
}

pub(crate) struct HttpLease(Arc<Transport>);

impl Drop for HttpLease {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Relaxed);
    }
}

pub(crate) struct BodyLease {
    state: Arc<Metrics>,
    bytes: u64,
}

impl Drop for BodyLease {
    fn drop(&mut self) {
        self.state
            .transport
            .body_bytes
            .fetch_sub(self.bytes, Relaxed);
    }
}

impl Metrics {
    pub(crate) fn reserve_body(self: &Arc<Self>, bytes: u64, limit: u64) -> Option<BodyLease> {
        if !super::reserve_amount(&self.transport.body_bytes, bytes, limit) {
            self.transport.body_refused.fetch_add(1, Relaxed);
            return None;
        }
        Some(BodyLease {
            state: self.clone(),
            bytes,
        })
    }
}

impl Transport {
    pub(crate) fn open_http(self: &Arc<Self>, limit: usize) -> Option<HttpLease> {
        if !super::reserve(&self.active, limit) {
            self.refused.fetch_add(1, Relaxed);
            return None;
        }
        Some(HttpLease(self.clone()))
    }
}

impl HttpLease {
    pub(crate) fn blocked(&self) {
        self.0.stalled.fetch_add(1, Relaxed);
    }
}

impl Transport {
    pub(crate) fn header_timeout(&self) {
        self.expired.fetch_add(1, Relaxed);
    }
    pub(crate) fn error(&self) {
        self.errors.fetch_add(1, Relaxed);
    }

    pub(crate) fn render_bodies(&self, t: &mut String, limit: u64) {
        gauge(
            t,
            "http_body_limit_bytes",
            "Aggregate budget for raw HTTP bodies through prompt preparation.",
            limit,
        );
        gauge(
            t,
            "http_body_reserved_bytes",
            "HTTP input bytes reserved, including upper bounds for chunked uploads.",
            self.body_bytes.load(Relaxed),
        );
        counter(
            t,
            "http_body_rejections_total",
            "Requests refused at the aggregate HTTP body limit.",
            &self.body_refused,
        );
    }

    pub(crate) fn render_admin(&self, t: &mut String, limit: usize) {
        gauge(
            t,
            "admin_connections",
            "Open connections on the dedicated probe listener.",
            self.active.load(Relaxed),
        );
        gauge(
            t,
            "max_admin_connections",
            "Connection limit on the dedicated probe listener.",
            limit as u64,
        );
        counter(
            t,
            "admin_rejections_total",
            "Connections refused at the dedicated probe limit.",
            &self.refused,
        );
        counter(
            t,
            "admin_header_timeouts_total",
            "Probe connections expired during header read.",
            &self.expired,
        );
        counter(
            t,
            "admin_write_timeouts_total",
            "Probe response writes without progress.",
            &self.stalled,
        );
        counter(
            t,
            "admin_connection_errors_total",
            "Probe listener HTTP protocol and I/O errors.",
            &self.errors,
        );
    }

    pub(crate) fn render(&self, t: &mut String, limit: usize) {
        gauge(
            t,
            "http_connections",
            "Open HTTP transports including keep-alive and upgraded sockets.",
            self.active.load(Relaxed),
        );
        gauge(
            t,
            "max_http_connections",
            "Total HTTP transport limit including upgraded sockets.",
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
