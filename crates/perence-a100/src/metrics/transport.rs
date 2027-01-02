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
    bodies: Arc<BytePool>,
    frames: Arc<BytePool>,
}

pub(crate) struct HttpLease(Arc<Transport>);

impl Drop for HttpLease {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Relaxed);
    }
}

#[derive(Default)]
struct BytePool {
    used: AtomicU64,
    refused: AtomicU64,
}

/// A reservation follows the allocation, independently of the client.
pub(crate) struct ByteLease {
    pool: Arc<BytePool>,
    bytes: u64,
}

impl Drop for ByteLease {
    fn drop(&mut self) {
        self.pool.used.fetch_sub(self.bytes, Relaxed);
    }
}

impl BytePool {
    fn acquire(self: &Arc<Self>, bytes: u64, limit: u64) -> Option<ByteLease> {
        if !super::reserve_amount(&self.used, bytes, limit) {
            self.refused.fetch_add(1, Relaxed);
            return None;
        }
        Some(ByteLease {
            pool: self.clone(),
            bytes,
        })
    }
}

impl Metrics {
    pub(crate) fn reserve_body(&self, bytes: u64, limit: u64) -> Option<ByteLease> {
        self.transport.bodies.acquire(bytes, limit)
    }
    pub(crate) fn reserve_images(&self, bytes: u64, limit: u64) -> Option<ByteLease> {
        self.transport.frames.acquire(bytes, limit)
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

    pub(crate) fn render_bodies(&self, t: &mut String, limit: u64, images: u64) {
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
            self.bodies.used.load(Relaxed),
        );
        counter(
            t,
            "http_body_rejections_total",
            "Requests refused at the aggregate HTTP body limit.",
            &self.bodies.refused,
        );
        gauge(
            t,
            "image_buffer_limit_bytes",
            "Maximum retained RGB allocation after prompt preparation.",
            images,
        );
        gauge(
            t,
            "image_buffer_reserved_bytes",
            "Retained RGB allocation awaiting visual encoding or release.",
            self.frames.used.load(Relaxed),
        );
        counter(
            t,
            "image_buffer_rejections_total",
            "Prepared jobs rejected by the RGB buffer budget.",
            &self.frames.refused,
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
