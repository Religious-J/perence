//! Keep the worker alive while HTTP finishes its accepted requests and
//! flushes streaming bodies. The external supervisor still owns hard kill.
use crate::metrics::Metrics;
use anyhow::{Context, Result};
use std::time::Duration;
use tokio::task::JoinHandle;

pub(crate) async fn supervise(
    worker: impl Future<Output = Result<()>>,
    mut server: JoinHandle<Result<()>>,
    signal: impl Future<Output = ()>,
    metrics: &Metrics,
    timeout: Duration,
) -> Result<()> {
    tokio::pin!(worker);
    tokio::select! {
        result=&mut worker=>{ server.abort(); return result; },
        result=&mut server=>return result?,
        _=signal=>{}
    }
    metrics.begin_drain();
    eprintln!("draining requests, timeout_ms={}", timeout.as_millis());
    let drain = async {
        tokio::try_join!(worker, async { (&mut server).await? })?;
        Ok(())
    };
    let result = tokio::time::timeout(timeout, drain).await;
    server.abort();
    result.context("service drain deadline exceeded")?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{Operation, Outcome};
    use std::{
        future::{pending, ready},
        sync::Arc,
    };
    use tokio::time::{sleep, timeout};

    #[tokio::test]
    async fn signal_waits_for_running_work_and_http_flush() {
        let m = Arc::<Metrics>::default();
        let active = m.begin(Operation::Chat, 2).unwrap();
        let state = m.clone();
        let (write, receive) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            state.drained().await;
            sleep(Duration::from_millis(5)).await;
            write.send("flushed").unwrap();
            Ok(())
        });
        let worker = async {
            m.draining().await;
            active.finish(Outcome::Success);
            assert_eq!(receive.await.unwrap(), "flushed");
            Ok(())
        };
        timeout(
            Duration::from_secs(1),
            supervise(worker, server, ready(()), &m, Duration::from_millis(600)),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(m.is_draining());
    }

    #[tokio::test]
    async fn drain_deadline_stops_a_blocked_listener_and_returns_an_error() {
        let m = Metrics::default();
        let (tx, mut rx) = tokio::sync::mpsc::channel::<()>(1);
        let server = tokio::spawn(async move {
            let _hold = tx;
            pending::<anyhow::Result<()>>().await
        });
        let result = supervise(pending(), server, ready(()), &m, Duration::from_millis(20)).await;
        assert!(result.unwrap_err().to_string().contains("drain"));
        assert_eq!(
            timeout(Duration::from_secs(1), rx.recv()).await.unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn worker_error_propagates_without_waiting_for_a_signal() {
        let m = Metrics::default();
        let server = tokio::spawn(pending::<anyhow::Result<()>>());
        let worker = ready(Err(anyhow::anyhow!("worker fault")));
        let result = timeout(
            Duration::from_secs(1),
            supervise(worker, server, pending(), &m, Duration::from_secs(1)),
        )
        .await
        .unwrap();
        assert_eq!(result.unwrap_err().to_string(), "worker fault");
    }
}
