use super::{Limits, Metrics, transport};
use axum::{Router, routing::get};
use std::{sync::Arc, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    time::{sleep, timeout},
};

fn metrics(state: &Metrics) -> String {
    let mut text = String::new();
    state.transport.render(&mut text, 1);
    text
}

async fn observe(state: &Metrics, needle: &str) {
    timeout(Duration::from_secs(3), async {
        while !metrics(state).lines().any(|line| line == needle) {
            sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("missing {needle} in {}", metrics(state)));
}

#[test]
fn validate_transport_budgets() {
    let base = Limits::new(100, 60000).unwrap();
    for (n, h, w) in [
        (0, 1, 1),
        (65537, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (1, 86_400_001, 1),
        (1, 1, 86_400_001),
    ] {
        assert!(base.with_http(n, h, w).is_err());
    }
    let valid = base.with_http(500, 30, 60).unwrap();
    assert_eq!(valid.max_http, 500);
    assert_eq!(valid.headers, Duration::from_millis(30));
    assert_eq!(valid.write_idle, Duration::from_millis(60));
}

#[tokio::test]
async fn cap_partial_headers_then_release_and_allow_slow_generation() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let tracker = Arc::new(Metrics::default());
    let limits = Limits::new(20, 5000)
        .unwrap()
        .with_http(1, 250, 100)
        .unwrap();
    let app = Router::new().route(
        "/",
        get(async || {
            sleep(Duration::from_millis(400)).await;
            "complete"
        }),
    );
    let task = tokio::spawn(transport::serve(listener, app, tracker.clone(), limits));
    let mut partial = TcpStream::connect(addr).await.unwrap();
    partial
        .write_all(b"GET / HTTP/1.1\r\nHost: local\r\n")
        .await
        .unwrap();
    observe(&tracker, "perence_http_connections 1").await;

    let mut overflow = TcpStream::connect(addr).await.unwrap();
    observe(&tracker, "perence_http_rejections_total 1").await;
    let mut buf = Vec::new();
    let read = timeout(Duration::from_secs(1), overflow.read_to_end(&mut buf))
        .await
        .unwrap();
    assert!(matches!(read, Ok(0) | Err(_)));
    observe(&tracker, "perence_http_header_timeouts_total 1").await;
    observe(&tracker, "perence_http_connections 0").await;
    timeout(Duration::from_secs(1), partial.read_to_end(&mut buf))
        .await
        .unwrap()
        .unwrap();

    let mut client = TcpStream::connect(addr).await.unwrap();
    client
        .write_all(b"GET / HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut data = String::new();
    timeout(Duration::from_secs(3), client.read_to_string(&mut data))
        .await
        .unwrap()
        .unwrap();
    assert!(data.starts_with("HTTP/1.1 200"), "{data:?}");
    assert!(data.ends_with("complete"));
    observe(&tracker, "perence_http_connections 0").await;
    observe(&tracker, "perence_http_write_timeouts_total 0").await;
    let _idle = TcpStream::connect(addr).await.unwrap();
    observe(&tracker, "perence_http_connections 1").await;
    tracker.begin_drain();
    timeout(Duration::from_secs(1), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    observe(&tracker, "perence_http_connections 0").await;
}

#[tokio::test]
async fn blocked_writes_have_an_idle_deadline_and_reset_after_progress() {
    let (stream, mut reader) = tokio::io::duplex(3);
    let tracker = Arc::new(Metrics::default());
    let mut writer = transport::WriteGuard::new(
        stream,
        Duration::from_millis(75),
        tracker.open_http(1).unwrap(),
    );
    writer.write_all(b"123").await.unwrap();
    assert!(
        timeout(Duration::from_millis(12), writer.write_all(b"4"))
            .await
            .is_err()
    );
    assert_eq!(reader.read_u8().await.unwrap(), b'1');
    writer.write_all(b"4").await.unwrap();
    sleep(Duration::from_millis(110)).await;
    assert!(
        timeout(Duration::from_millis(12), writer.write_all(b"5"))
            .await
            .is_err()
    );
    let result = timeout(Duration::from_secs(1), writer.write_all(b"5"))
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(result.kind(), std::io::ErrorKind::TimedOut);
    observe(&tracker, "perence_http_write_timeouts_total 1").await;
}

#[tokio::test]
async fn upgraded_websocket_still_counts_against_the_fd_budget() {
    use axum::extract::WebSocketUpgrade;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let tracker = Arc::new(Metrics::default());
    let limits = Limits::new(20, 1000)
        .unwrap()
        .with_http(1, 1000, 1000)
        .unwrap();
    let router = Router::new().route(
        "/",
        get(async |ws: WebSocketUpgrade| {
            ws.on_upgrade(async |mut socket| {
                let _ = socket.recv().await;
            })
        }),
    );
    let task = tokio::spawn(transport::serve(listener, router, tracker.clone(), limits));
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/"))
        .await
        .unwrap();
    let mut excess = TcpStream::connect(addr).await.unwrap();
    let mut data = Vec::new();
    let eof = timeout(Duration::from_millis(300), excess.read_to_end(&mut data)).await;
    assert!(
        matches!(eof, Ok(Ok(0) | Err(_))),
        "a WebSocket upgrade released its transport lease"
    );
    observe(&tracker, "perence_http_rejections_total 1").await;
    observe(&tracker, "perence_http_connections 1").await;
    ws.close(None).await.unwrap();
    observe(&tracker, "perence_http_connections 0").await;
    tracker.begin_drain();
    timeout(Duration::from_secs(1), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}
