//! Bound resources used before a request reaches admission and after the
//! last token has been sent to the stream. Header waits exclude generation.
use super::{Limits, Metrics};
use axum::{Router, serve::Listener};
use hyper::server::conn::http1;
use hyper_util::{
    rt::{TokioIo, TokioTimer},
    service::TowerToHyperService,
};
use std::{
    io::{self, IoSlice},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::TcpListener,
    task::JoinSet,
    time::{Sleep, sleep},
};

/// Start a timer only if a write blocks. Any progress cancels the timer.
/// Unblocked connections allocate no timers on the token delivery path.
pub(super) struct WriteGuard<T> {
    stream: T,
    timeout: Duration,
    pending: Option<Pin<Box<Sleep>>>,
    lease: crate::metrics::HttpLease,
}

impl<T> WriteGuard<T> {
    pub(super) fn new(stream: T, timeout: Duration, lease: crate::metrics::HttpLease) -> Self {
        Self {
            stream,
            timeout,
            pending: None,
            lease,
        }
    }

    fn track<V>(
        &mut self,
        cx: &mut Context<'_>,
        result: Poll<io::Result<V>>,
    ) -> Poll<io::Result<V>> {
        if result.is_ready() {
            self.pending = None;
            return result;
        }
        let timer = self
            .pending
            .get_or_insert_with(|| Box::pin(sleep(self.timeout)));
        if timer.as_mut().poll(cx).is_pending() {
            return Poll::Pending;
        }
        self.pending = None;
        self.lease.blocked();
        Poll::Ready(Err(io::ErrorKind::TimedOut.into()))
    }
}

impl<T: AsyncRead + Unpin> AsyncRead for WriteGuard<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_read(cx, buf)
    }
}

impl<T: AsyncWrite + Unpin> AsyncWrite for WriteGuard<T> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let result = Pin::new(&mut self.stream).poll_write(cx, buf);
        self.track(cx, result)
    }
    fn is_write_vectored(&self) -> bool {
        self.stream.is_write_vectored()
    }
    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let result = Pin::new(&mut self.stream).poll_write_vectored(cx, buf);
        self.track(cx, result)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }
}

pub(super) const ADMIN_CONNECTIONS: usize = 16;

pub(super) async fn serve(
    listener: TcpListener,
    router: Router,
    tracker: Arc<Metrics>,
    limits: Limits,
) -> anyhow::Result<()> {
    listen(
        listener,
        router,
        tracker.clone(),
        limits,
        tracker.transport.clone(),
    )
    .await
}

pub(super) async fn admin(
    listener: TcpListener,
    router: Router,
    tracker: Arc<Metrics>,
    limits: Limits,
) -> anyhow::Result<()> {
    // Scrapes and health probes must remain possible when every inference
    // socket is occupied. Give them an independent, bounded connection pool.
    let limits = limits.with_http(ADMIN_CONNECTIONS, 5000, 5000)?;
    listen(
        listener,
        router,
        tracker.clone(),
        limits,
        tracker.admin.clone(),
    )
    .await
}

async fn listen(
    mut listener: TcpListener,
    router: Router,
    tracker: Arc<Metrics>,
    limits: Limits,
    pool: Arc<crate::metrics::Transport>,
) -> anyhow::Result<()> {
    let mut clients = JoinSet::new();
    let drained = tracker.drained();
    tokio::pin!(drained);
    loop {
        // Keep Axum's backoff on transient accept failures. JoinSet aborts
        // outstanding clients if our supervisor cancels the server task.
        let (stream, _) = tokio::select! {
            biased;
            _=&mut drained=>break,
            done=clients.join_next(),if !clients.is_empty()=>{
                if let Some(result)=done {result?;}
                continue;
            }
            socket=Listener::accept(&mut listener)=>socket,
        };
        let Some(lease) = pool.open_http(limits.max_http) else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        let service = TowerToHyperService::new(router.clone());
        let state = tracker.clone();
        let channel = pool.clone();
        clients.spawn(async move {
            // Keep the lease with the socket, including after Hyper hands
            // the upgraded stream off to a realtime task.
            let io = TokioIo::new(WriteGuard::new(stream, limits.write_idle, lease));
            let connection = http1::Builder::new()
                .timer(TokioTimer::new())
                .header_read_timeout(limits.headers)
                .serve_connection(io, service)
                .with_upgrades();
            tokio::pin!(connection);
            let end = tokio::select! {
                result=&mut connection=>result,
                _=state.drained()=>{
                    connection.as_mut().graceful_shutdown();
                    connection.await
                }
            };
            if let Err(err) = end {
                if err.is_timeout() {
                    channel.header_timeout();
                } else {
                    channel.error();
                }
            }
        });
    }
    drop(listener);
    while let Some(done) = clients.join_next().await {
        done?;
    }
    Ok(())
}
