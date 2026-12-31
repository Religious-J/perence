use super::*;
use axum::{body::Body, http::Request as HttpRequest};
use std::time::Instant;
use tower::ServiceExt;

fn service(m: Arc<Metrics>) -> (Router, mpsc::Receiver<Job>) {
    let (tx, rx) = mpsc::channel(1);
    let tok = Qwen4Tokenizer::from_in_memory(
        (0u8..=255).map(|c| (vec![c], i32::from(c))).collect(),
        Default::default(),
    )
    .unwrap();
    let settings = Limits::new(1, 500)
        .unwrap()
        .with_worker_timeout(3000)
        .unwrap();
    (
        observed_state(
            Arc::new(tok),
            tx,
            1024,
            1,
            std::net::Ipv4Addr::LOCALHOST.into(),
            Format::Fp8,
            (m, settings),
        )
        .public_routes(false),
        rx,
    )
}

async fn request(app: &Router, uri: &str) -> Response {
    let req = if uri == "/v1/chat/completions" {
        HttpRequest::post(uri)
    } else {
        HttpRequest::get(uri)
    };
    app.clone()
        .oneshot(req.body(Body::empty()).unwrap())
        .await
        .unwrap()
}

#[tokio::test]
async fn watchdog_ignores_idle_and_recovers_on_worker_progress() {
    let start = Instant::now() - Duration::from_secs(4);
    let mut observations = Metrics::default();
    observations.progress = crate::metrics::Progress::new(start);
    let m = Arc::new(observations);
    let (app, _rx) = service(m.clone());
    assert_eq!(request(&app, "/livez").await.status(), StatusCode::OK);
    m.progress.busy_at(Instant::now());
    assert_eq!(request(&app, "/readyz").await.status(), StatusCode::OK);
    m.progress.busy_at(start);
    for path in [
        "/health",
        "/ping",
        "/livez",
        "/readyz",
        "/v1/chat/completions",
    ] {
        assert_eq!(
            request(&app, path).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
    let scrape = request(&app, "/metrics").await;
    assert_eq!(scrape.status(), StatusCode::OK);
    let body = axum::body::to_bytes(scrape.into_body(), 1 << 20)
        .await
        .unwrap();
    let text = std::str::from_utf8(&body).unwrap();
    assert!(text.contains("perence_ready 0\n"));
    assert!(text.contains("perence_worker_live 0\n"));
    m.progress.busy_at(Instant::now());
    assert_eq!(request(&app, "/readyz").await.status(), StatusCode::OK);
    m.progress.idle();
    assert_eq!(m.progress.busy_for(), Duration::ZERO);
    assert_eq!(request(&app, "/livez").await.status(), StatusCode::OK);
    assert!(Limits::new(1, 500).unwrap().with_worker_timeout(0).is_err());
}

#[tokio::test]
async fn drain_is_idempotent_keeps_liveness_and_metrics_and_refuses_even_when_full() {
    let m = Arc::<Metrics>::default();
    let (app, _rx) = service(m.clone());
    let active = m.begin(Operation::Chat, 1).unwrap();
    let lease = active.lease.clone();
    m.begin_drain();
    m.begin_drain();
    for path in ["/health", "/readyz", "/ping", "/v1/chat/completions"] {
        assert_eq!(
            request(&app, path).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
    for path in ["/livez", "/metrics"] {
        assert_eq!(request(&app, path).await.status(), StatusCode::OK);
    }
    let mut drained = Box::pin(m.drained());
    assert!(futures_util::poll!(&mut drained).is_pending());
    active.finish(Outcome::Success);
    assert!(futures_util::poll!(&mut drained).is_pending());
    drop(lease);
    tokio::time::timeout(Duration::from_millis(100), drained)
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_millis(100), m.drained())
        .await
        .unwrap();
    let reply = request(&app, "/v1/chat/completions").await;
    assert_eq!(reply.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn normal_idle_does_not_close_http_and_can_drain_after_waiters_register() {
    let m = Arc::<Metrics>::default();
    let mut drained = Box::pin(m.drained());
    assert!(futures_util::poll!(&mut drained).is_pending());
    let mut waiter = Box::pin(m.draining());
    assert!(futures_util::poll!(&mut waiter).is_pending());
    m.begin_drain();
    tokio::time::timeout(Duration::from_millis(100), drained)
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_millis(100), waiter)
        .await
        .unwrap();
}
