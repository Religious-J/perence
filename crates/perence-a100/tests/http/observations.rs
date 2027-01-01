use super::*;

async fn query(app: &Router, path: &str) -> Response {
    app.clone()
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap()
}

async fn scrape(app: &Router) -> String {
    let reply = query(app, "/metrics").await;
    assert_eq!(reply.status(), StatusCode::OK);
    assert_eq!(
        reply.headers()["content-type"],
        "text/plain; version=0.0.4; charset=utf-8"
    );
    assert_eq!(reply.headers()["cache-control"], "no-store");
    body(reply).await
}

fn value(text: &str, field: &str) -> f64 {
    let matches: Vec<_> = text
        .lines()
        .filter_map(|line| line.strip_prefix(field)?.strip_prefix(' '))
        .collect();
    assert_eq!(matches.len(), 1, "missing or duplicate {field}");
    matches[0].parse().unwrap()
}

fn count(text: &str, endpoint: &str, outcome: &str) -> f64 {
    value(
        text,
        &format!("perence_requests_total{{operation=\"{endpoint}\",outcome=\"{outcome}\"}}"),
    )
}

fn histogram(text: &str, name: &str, n: usize) {
    let family = format!("perence_{name}_seconds");
    assert!(text.contains(&format!("# TYPE {family} histogram\n")));
    assert!(text.contains(&format!("# HELP {family} ")));
    assert_eq!(value(text, &format!("{family}_count")), n as f64);
    assert!(value(text, &format!("{family}_sum")).is_finite());
    let mut bounds = Vec::new();
    let mut last = 0;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(&format!("{family}_bucket{{le=\"")) {
            let (le, bucket) = rest.split_once("\"} ").unwrap();
            let upper: f64 = le.parse().unwrap();
            assert!(bounds.last().is_none_or(|&lower| lower < upper));
            bounds.push(upper);
            let total = bucket.parse::<usize>().unwrap();
            assert!(total >= last);
            last = total;
        }
    }
    assert!(bounds.len() >= 10);
    assert_eq!(bounds.last(), Some(&f64::INFINITY));
    assert_eq!(last, n);
}

#[tokio::test]
async fn probes_and_metrics_survive_worker_loss() {
    let (app, rx) = server();
    for path in ["/health", "/ping", "/livez", "/readyz"] {
        assert_eq!(query(&app, path).await.status(), StatusCode::OK);
    }
    let text = scrape(&app).await;
    assert_eq!(value(&text, "perence_ready"), 1.);
    assert_eq!(value(&text, "perence_max_slots"), 16.);
    assert_eq!(value(&text, "perence_admission_capacity"), 8.);
    assert_eq!(value(&text, "perence_admission_used"), 0.);
    assert_eq!(value(&text, "perence_requests_in_flight"), 0.);
    histogram(&text, "time_to_first_token", 0);
    drop(rx);
    for path in ["/health", "/ping", "/livez", "/readyz"] {
        assert_eq!(
            query(&app, path).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
    let response = app.clone().oneshot(chat(json!({}), &[])).await.unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let text = scrape(&app).await;
    assert_eq!(value(&text, "perence_ready"), 0.);
    assert_eq!(count(&text, "chat", "unavailable"), 1.);
}

#[tokio::test]
async fn service_scoped_metrics_include_generation_and_exclude_sensitive_fields() {
    let (app, mut rx) = server();
    let (other, _rx) = server();
    let mut prompts = 0;
    for stream in [true, false] {
        let req = chat(
            json!({"stream":stream,"reasoning_effort":"none","user":"unique-person-2929",
                   "messages":[{"role":"user","content":"sensitive-119900"}]}),
            &[
                ("authorization", "Bearer never-expose-1"),
                ("x-perence-run-id", "id-90"),
            ],
        );
        let (job, handle) = submit(&app, &mut rx, req).await;
        assert_eq!(value(&scrape(&app).await, "perence_requests_in_flight"), 1.);
        prompts += job.tokens.len();
        job.response.send(Event::Cached(4)).unwrap();
        tokens(&job, "abc");
        job.response
            .send(Event::Stats {
                drafted: 6,
                checked: 4,
                accepted: 2,
            })
            .unwrap();
        done(&job, 4);
        let reply = handle.await.unwrap();
        assert_eq!(reply.status(), StatusCode::OK);
        let _ = body(reply).await;
    }
    let text = scrape(&app).await;
    assert_eq!(count(&text, "chat", "success"), 2.);
    assert_eq!(value(&text, "perence_requests_in_flight"), 0.);
    assert_eq!(value(&text, "perence_prompt_tokens_total"), prompts as f64);
    assert_eq!(value(&text, "perence_cached_tokens_total"), 8.);
    assert_eq!(value(&text, "perence_generation_tokens_total"), 6.);
    assert_eq!(value(&text, "perence_draft_tokens_total"), 12.);
    assert_eq!(value(&text, "perence_accepted_tokens_total"), 4.);
    assert_eq!(value(&text, "perence_checked_tokens_total"), 8.);
    histogram(&text, "time_to_first_token", 2);
    histogram(&text, "time_per_output_token", 2);
    histogram(&text, "inter_token", 4);
    histogram(&text, "prompt_preparation", 2);
    assert_eq!(value(&text, "perence_preparing_requests"), 0.);
    assert_eq!(value(&text, "perence_prepared_images_total"), 0.);
    assert_eq!(value(&text, "perence_encoded_images_total"), 0.);
    histogram(&text, "request_duration", 2);
    for private in [
        "unique-person",
        "sensitive-119900",
        "never-expose-1",
        "id-90",
        "chatcmpl-",
    ] {
        assert!(!text.contains(private));
    }
    assert_eq!(count(&scrape(&other).await, "chat", "success"), 0.);
}

#[tokio::test]
async fn failures_and_abandoned_streams_do_not_record_success() {
    let (app, mut rx) = server();
    let invalid = chat(json!({"max_tokens":0}), &[]);
    assert_eq!(
        app.clone().oneshot(invalid).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );
    let (a, response) = submit(&app, &mut rx, chat(json!({"stream":true}), &[])).await;
    a.response.send(Event::Cached(0)).unwrap();
    let res = response.await.unwrap();
    assert_eq!(value(&scrape(&app).await, "perence_requests_in_flight"), 1.);
    drop(res);
    let (b, response) = submit(&app, &mut rx, chat(json!({"stream":true}), &[])).await;
    b.response.send(Event::Cached(0)).unwrap();
    b.response.send(Event::Error("testing".into())).unwrap();
    assert!(body(response.await.unwrap()).await.contains("testing"));
    let (c, response) = submit(&app, &mut rx, chat(json!({}), &[])).await;
    drop(c);
    assert_eq!(
        response.await.unwrap().status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    let text = scrape(&app).await;
    assert_eq!(count(&text, "chat", "invalid"), 1.);
    assert_eq!(count(&text, "chat", "cancelled"), 1.);
    assert_eq!(count(&text, "chat", "error"), 2.);
    assert_eq!(count(&text, "chat", "success"), 0.);
    assert_eq!(value(&text, "perence_requests_in_flight"), 0.);
    histogram(&text, "request_duration", 0);
}

#[tokio::test]
async fn realtime_accounting_includes_submitted_live_typing_and_cancellation() {
    let (app, mut rx) = server();
    let target = app.clone();
    let (client, peer) = tokio::io::duplex(1 << 16);
    tokio::spawn(async move { axum::serve(InMemory(Some(peer)), target).await.unwrap() });
    let (mut ws, _) = tokio_tungstenite::client_async("ws://localhost/v1/realtime", client)
        .await
        .unwrap();
    assert_eq!(frame(&mut ws).await["type"], "session.created");
    send(&mut ws,json!({"type":"session.update","session":{"reasoning_effort":"none","live_typing":{"enabled":true}}})).await;
    assert_eq!(frame(&mut ws).await["type"], "session.updated");
    send(&mut ws,json!({"type":"input_buffer.append","delta":"Explain how a lunar eclipse occurs in simple words please"})).await;
    let draft = timeout(Duration::from_secs(2), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(draft.action, Action::Prewarm);
    assert_eq!(value(&scrape(&app).await, "perence_requests_in_flight"), 1.);
    done(&draft, 0);
    timeout(Duration::from_secs(2), draft.response.closed())
        .await
        .unwrap();
    send(&mut ws, json!({"type":"input_buffer.commit"})).await;
    send(&mut ws, json!({"type":"response.create"})).await;
    let job = timeout(Duration::from_secs(2), rx.recv())
        .await
        .unwrap()
        .unwrap();
    send(&mut ws, json!({"type":"response.cancel"})).await;
    timeout(Duration::from_secs(2), job.response.closed())
        .await
        .unwrap();
    let text = scrape(&app).await;
    assert_eq!(count(&text, "prewarm", "success"), 1.);
    assert_eq!(count(&text, "realtime", "cancelled"), 1.);
    assert_eq!(value(&text, "perence_requests_in_flight"), 0.);
}

#[tokio::test]
async fn cache_operations_have_separate_outcomes_and_no_generation_latency() {
    let (app, mut rx) = server();
    let content =
        json!({"messages":[{"role":"user","content":"Hello"}],"tenant_id":"t","run_id":"r"});
    let warm = Request::post("/v1/prewarm")
        .body(Body::from(content.to_string()))
        .unwrap();
    let (job, handle) = submit(&app, &mut rx, warm).await;
    done(&job, 0);
    assert_eq!(handle.await.unwrap().status(), StatusCode::OK);
    let del = Request::delete("/v1/cache/run/r")
        .header("x-perence-tenant-id", "t")
        .body(Body::empty())
        .unwrap();
    let (job, handle) = submit(&app, &mut rx, del).await;
    done(&job, 0);
    assert_eq!(handle.await.unwrap().status(), StatusCode::NO_CONTENT);
    let text = scrape(&app).await;
    assert_eq!(count(&text, "prewarm", "success"), 1.);
    assert_eq!(count(&text, "delete", "success"), 1.);
    histogram(&text, "request_duration", 0);
    assert_eq!(value(&text, "perence_requests_in_flight"), 0.);
}

#[tokio::test]
async fn slow_consumer_terminates_once_and_is_observable() {
    let (app, mut rx) = server();
    let (job, reply) = submit(&app, &mut rx, chat(json!({"stream":true}), &[])).await;
    job.response.send(Event::Cached(0)).unwrap();
    let response = reply.await.unwrap();
    for _ in 0..1024 {
        job.response.send(Event::Token(45)).unwrap();
    }
    let pending = scrape(&app).await;
    assert_eq!(value(&pending, "perence_emitted_tokens_total"), 1024.);
    assert_eq!(value(&pending, "perence_generation_tokens_total"), 0.);
    assert!(job.response.send(Event::Token(45)).is_err());
    assert!(job.response.send(Event::Token(45)).is_err());
    assert!(body(response).await.contains("response reader fell behind"));
    let text = scrape(&app).await;
    assert_eq!(value(&text, "perence_stalled_responses_total"), 1.);
    assert_eq!(value(&text, "perence_emitted_tokens_total"), 1024.);
    assert_eq!(value(&text, "perence_generation_tokens_total"), 0.);
    assert_eq!(count(&text, "chat", "error"), 1.);
}

#[tokio::test]
async fn prompt_plus_output_must_fit_before_submission_including_last_unwritten_token() {
    let (app, mut rx) = server();
    let (job, response) = submit(&app, &mut rx, chat(json!({"max_tokens":1}), &[])).await;
    let maximum = 65536 + 1 - job.tokens.len();
    done(&job, 0);
    assert_eq!(response.await.unwrap().status(), StatusCode::OK);
    let (job, response) = submit(&app, &mut rx, chat(json!({"max_tokens":maximum}), &[])).await;
    assert_eq!(job.max_tokens, maximum);
    done(&job, 0);
    assert_eq!(response.await.unwrap().status(), StatusCode::OK);
    let request = chat(json!({"max_tokens":maximum+1}), &[]);
    let response = timeout(Duration::from_secs(1), app.clone().oneshot(request))
        .await
        .expect("submitted impossible sequence")
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(rx.is_empty());
    assert_eq!(count(&scrape(&app).await, "chat", "invalid"), 1.);
}

fn limited(inflight: usize, timeout_ms: u64, channel: usize) -> (Router, mpsc::Receiver<Job>) {
    use perence_a100::{http::Limits, weights::Format};
    let (tx, rx) = mpsc::channel(channel);
    let app = Limits::new(inflight, timeout_ms).unwrap().router(
        tokenizer(),
        tx,
        65536,
        1,
        std::net::Ipv4Addr::LOCALHOST.into(),
        Format::Int8,
    );
    (app, rx)
}

#[test]
fn bounds_on_admission_limits_are_checked() {
    use perence_a100::http::Limits;
    assert!(Limits::new(0, 1000).is_err());
    assert!(Limits::new(1, 0).is_err());
    assert!(Limits::new(usize::MAX, 1).is_err());
    assert!(Limits::new(1, u64::MAX).is_err());
}

#[tokio::test]
async fn overload_rejects_before_reading_and_releases_on_abandoned_body() {
    let (app, mut rx) = limited(1, 3000, 8);
    let (job, reply) = submit(&app, &mut rx, chat(json!({"stream":true}), &[])).await;
    job.response.send(Event::Cached(0)).unwrap();
    let response = reply.await.unwrap();
    let read_never = futures_util::stream::pending::<Result<axum::body::Bytes, std::io::Error>>();
    let request = Request::post("/v1/chat/completions")
        .body(Body::from_stream(read_never))
        .unwrap();
    let denied = timeout(Duration::from_millis(300), app.clone().oneshot(request))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(denied.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(denied.headers()["retry-after"], "1");
    assert!(body(denied).await.contains("rate_limit_error"));
    let text = scrape(&app).await;
    assert_eq!(value(&text, "perence_max_in_flight"), 1.);
    assert_eq!(value(&text, "perence_requests_in_flight"), 1.);
    assert_eq!(count(&text, "chat", "overloaded"), 1.);
    assert_eq!(query(&app, "/readyz").await.status(), StatusCode::OK);
    drop(response);
    let (next, reply) = submit(&app, &mut rx, chat(json!({}), &[])).await;
    done(&next, 0);
    assert_eq!(reply.await.unwrap().status(), StatusCode::OK);
    assert_eq!(value(&scrape(&app).await, "perence_requests_in_flight"), 0.);
}

#[tokio::test]
async fn post_admission_deadline_is_absolute_even_for_unpolled_bodies() {
    use perence_a100::{http::Limits, weights::Format};
    let base = Limits::new(1, 3000).unwrap();
    assert!(base.with_inference_timeout(0).is_ok());
    assert!(base.with_inference_timeout(86_400_001).is_err());
    let (tx, mut rx) = mpsc::channel(2);
    let app = base.with_inference_timeout(150).unwrap().router(
        tokenizer(),
        tx,
        65536,
        1,
        std::net::Ipv4Addr::LOCALHOST.into(),
        Format::Int8,
    );
    let (job, reply) = submit(&app, &mut rx, chat(json!({}), &[])).await;
    tokio::time::sleep(Duration::from_millis(190)).await;
    assert!(
        !job.response.is_closed(),
        "queued time counted against generation"
    );
    job.response.send(Event::Cached(0)).unwrap();
    tokens(&job, "OK");
    done(&job, 0);
    assert_eq!(reply.await.unwrap().status(), StatusCode::OK);
    let (job, reply) = submit(&app, &mut rx, chat(json!({}), &[])).await;
    job.response.send(Event::Cached(0)).unwrap();
    tokens(&job, "one");
    let reply = timeout(Duration::from_secs(2), reply)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reply.status(), StatusCode::GATEWAY_TIMEOUT);
    assert!(body(reply).await.contains("inference deadline"));
    assert!(job.response.is_closed());
    let (job, reply) = submit(&app, &mut rx, chat(json!({"stream":true}), &[])).await;
    job.response.send(Event::Cached(0)).unwrap();
    let reply = reply.await.unwrap();
    assert_eq!(reply.status(), StatusCode::OK);
    // No body polls while the GPU produces events. An independent job
    // deadline must still let the worker drop this session.
    tokens(&job, "still");
    timeout(Duration::from_secs(2), job.response.closed())
        .await
        .unwrap();
    assert!(job.response.is_closed());
    assert!(job.response.send(Event::Token(1)).is_err());
    let text = body(reply).await;
    assert!(text.contains("inference deadline"));
    assert_eq!(text.matches("data: [DONE]").count(), 1);
    let m = scrape(&app).await;
    assert_eq!(count(&m, "chat", "inference_timeout"), 2.);
    assert_eq!(count(&m, "chat", "queue_timeout"), 0.);
    assert_eq!(count(&m, "chat", "error"), 0.);
    assert_eq!(count(&m, "chat", "success"), 1.);
    assert_eq!(value(&m, "perence_inference_timeout_seconds"), 0.15);
    assert_eq!(value(&m, "perence_requests_in_flight"), 0.);
}

#[tokio::test]
async fn post_admission_deadline_covers_cache_writes_without_marking_worker_unhealthy() {
    use perence_a100::{http::Limits, weights::Format};
    let (tx, mut rx) = mpsc::channel(2);
    let app = Limits::new(2, 3000)
        .unwrap()
        .with_inference_timeout(100)
        .unwrap()
        .router(
            tokenizer(),
            tx,
            65536,
            1,
            std::net::Ipv4Addr::LOCALHOST.into(),
            Format::Int8,
        );
    let content =
        json!({"messages":[{"role":"user","content":"Hello"}],"tenant_id":"t","run_id":"r"});
    let warm = Request::post("/v1/prewarm")
        .body(Body::from(content.to_string()))
        .unwrap();
    let (job, reply) = submit(&app, &mut rx, warm).await;
    job.response.send(Event::Cached(0)).unwrap();
    let reply = timeout(Duration::from_secs(2), reply)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reply.status(), StatusCode::GATEWAY_TIMEOUT);
    assert!(job.response.is_closed());
    assert_eq!(
        count(&scrape(&app).await, "prewarm", "inference_timeout"),
        1.
    );
    assert_eq!(query(&app, "/readyz").await.status(), StatusCode::OK);
}

#[tokio::test]
async fn queue_deadline_abandons_unadmitted_jobs_but_does_not_cut_generation_short() {
    let (app, mut rx) = limited(3, 160, 2);
    let (job, reply) = submit(&app, &mut rx, chat(json!({"stream":true}), &[])).await;
    let missed = timeout(Duration::from_secs(1), reply)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(missed.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(missed.headers()["retry-after"], "1");
    assert!(body(missed).await.contains("queue"));
    assert!(job.response.is_closed());
    let (job, reply) = submit(&app, &mut rx, chat(json!({}), &[])).await;
    job.response.send(Event::Cached(0)).unwrap();
    tokio::time::sleep(Duration::from_millis(210)).await;
    tokens(&job, "OK");
    done(&job, 0);
    assert_eq!(reply.await.unwrap().status(), StatusCode::OK);
    let text = scrape(&app).await;
    assert_eq!(count(&text, "chat", "queue_timeout"), 1.);
    assert_eq!(count(&text, "chat", "success"), 1.);
    assert_eq!(value(&text, "perence_requests_in_flight"), 0.);
}

#[tokio::test]
async fn stalled_upload_and_full_worker_channel_share_the_admission_deadline() {
    let (app, mut rx) = limited(4, 500, 1);
    let pending = futures_util::stream::pending::<Result<axum::body::Bytes, std::io::Error>>();
    let request = Request::post("/v1/chat/completions")
        .body(Body::from_stream(pending))
        .unwrap();
    let missed = timeout(Duration::from_secs(1), app.clone().oneshot(request))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(missed.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(rx.capacity(), 1);
    // A timed-out job is still in the channel until the worker reaps it.
    // This makes the full-channel condition deterministic without a race
    // between the blocking tokenizer and the polling task.
    let first = timeout(
        Duration::from_secs(2),
        app.clone().oneshot(chat(json!({}), &[])),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(first.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(rx.len(), 1);
    assert_eq!(rx.capacity(), 0);
    let second = timeout(
        Duration::from_secs(1),
        app.clone().oneshot(chat(json!({}), &[])),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(second.status(), StatusCode::SERVICE_UNAVAILABLE);
    let job = rx.recv().await.unwrap();
    assert!(job.response.is_closed());
    assert!(rx.is_empty());
    let text = scrape(&app).await;
    assert_eq!(count(&text, "chat", "queue_timeout"), 3.);
    assert_eq!(value(&text, "perence_admission_used"), 0.);
}

#[tokio::test]
async fn failed_body_extraction_is_counted_in_admission() {
    let (app, _rx) = limited(1, 1000, 1);
    let broken = futures_util::stream::once(async {
        Err::<axum::body::Bytes, _>(std::io::Error::other("unsafe-body-text"))
    });
    let request = Request::post("/v1/chat/completions")
        .body(Body::from_stream(broken))
        .unwrap();
    let reply = app.clone().oneshot(request).await.unwrap();
    assert_eq!(reply.status(), StatusCode::BAD_REQUEST);
    assert!(!body(reply).await.contains("unsafe-body-text"));
    assert_eq!(count(&scrape(&app).await, "chat", "invalid"), 1.);
}

#[tokio::test]
async fn slow_upload_uses_a_request_slot_but_never_holds_the_only_worker_permit() {
    let (app, rx) = limited(2, 1000, 1);
    let pending = futures_util::stream::pending::<Result<axum::body::Bytes, std::io::Error>>();
    let request = Request::post("/v1/chat/completions")
        .body(Body::from_stream(pending))
        .unwrap();
    let mut slow = Box::pin(app.clone().oneshot(request));
    assert!(futures_util::poll!(&mut slow).is_pending());
    assert_eq!(value(&scrape(&app).await, "perence_requests_in_flight"), 1.);
    assert_eq!(rx.capacity(), 1);
    drop(slow);
    assert_eq!(value(&scrape(&app).await, "perence_requests_in_flight"), 0.);
}

#[tokio::test]
async fn aggregate_upload_limit_recovers_after_cancel_and_before_streaming() {
    use perence_a100::{http::Limits, weights::Format};
    let limits = Limits::new(8, 5000)
        .unwrap()
        .with_input_limits(1, 4096, 16384)
        .unwrap();
    assert!(limits.with_body_budget(4095).is_err());
    assert!(limits.with_body_budget(u64::MAX).is_err());
    assert!(
        limits
            .with_body_budget(4096)
            .unwrap()
            .with_input_limits(1, 8192, 1024)
            .is_err()
    );
    let (tx, mut rx) = mpsc::channel(4);
    let app = limits.with_body_budget(4096).unwrap().router(
        tokenizer(),
        tx,
        65536,
        1,
        std::net::Ipv4Addr::LOCALHOST.into(),
        Format::Int8,
    );
    let pending = futures_util::stream::pending::<Result<axum::body::Bytes, std::io::Error>>();
    // Chunked bodies have no size hint. Do not rely on a user-supplied
    // header to discount a streaming upload.
    let request = Request::post("/v1/chat/completions")
        .header("content-length", "1")
        .body(Body::from_stream(pending))
        .unwrap();
    let mut slow = Box::pin(app.clone().oneshot(request));
    assert!(futures_util::poll!(&mut slow).is_pending());
    let text = scrape(&app).await;
    assert_eq!(value(&text, "perence_http_body_limit_bytes"), 4096.);
    assert_eq!(value(&text, "perence_http_body_reserved_bytes"), 4096.);
    let refused = app.clone().oneshot(chat(json!({}), &[])).await.unwrap();
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(refused.headers()["retry-after"], "1");
    let huge = Request::post("/v1/chat/completions")
        .body(Body::from(vec![0u8; 4097]))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(huge).await.unwrap().status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
    assert!(rx.is_empty());
    assert_eq!(rx.capacity(), 4);
    drop(slow);
    let (job, reply) = submit(&app, &mut rx, chat(json!({"stream":true}), &[])).await;
    let text = scrape(&app).await;
    assert_eq!(value(&text, "perence_http_body_reserved_bytes"), 0.);
    assert_eq!(value(&text, "perence_http_body_rejections_total"), 1.);
    assert_eq!(value(&text, "perence_requests_in_flight"), 1.);
    assert_eq!(count(&text, "chat", "overloaded"), 1.);
    assert_eq!(count(&text, "chat", "invalid"), 1.);
    reply.abort();
    drop(job);
}

#[test]
fn cancelled_tokenization_remains_bounded_after_the_handler_exits() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let (app, rx) = limited(1, 1000, 1);
        let (release, hold) = std::sync::mpsc::channel();
        let occupied = tokio::task::spawn_blocking(move || hold.recv());
        let mut pending = Box::pin(app.clone().oneshot(chat(json!({}), &[])));
        assert!(futures_util::poll!(&mut pending).is_pending());
        drop(pending);
        assert_eq!(rx.capacity(), 1);
        let text = scrape(&app).await;
        assert_eq!(value(&text, "perence_preparing_requests"), 1.);
        assert!(value(&text, "perence_http_body_reserved_bytes") > 0.);
        histogram(&text, "prompt_preparation", 0);
        let rejected = app.clone().oneshot(chat(json!({}), &[])).await.unwrap();
        assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
        release.send(()).unwrap();
        occupied.await.unwrap().unwrap();
        tokio::task::spawn_blocking(|| {}).await.unwrap();
        let text = scrape(&app).await;
        assert_eq!(value(&text, "perence_requests_in_flight"), 0.);
        assert_eq!(count(&text, "chat", "cancelled"), 1.);
        assert_eq!(value(&text, "perence_preparing_requests"), 0.);
        assert_eq!(value(&text, "perence_http_body_reserved_bytes"), 0.);
        histogram(&text, "prompt_preparation", 1);
        assert!(rx.is_empty());
    });
}

#[tokio::test]
async fn vision_inputs_and_encoding_are_distinct_even_for_multi_image_requests() {
    use base64::Engine;
    let (app, mut rx) = server();
    let mut buf = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(128, 128)
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    let data = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
    let image =
        json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{data}")}});
    let req = chat(
        json!({"messages":[{"role":"user","content":[image,image,{"type":"text","text":"Describe."}]}]}),
        &[],
    );
    let (job, resp) = submit(&app, &mut rx, req).await;
    let text = scrape(&app).await;
    assert_eq!(job.images.len(), 2);
    assert_eq!(value(&text, "perence_prepared_images_total"), 2.);
    assert_eq!(value(&text, "perence_prepared_image_tokens_total"), 128.);
    assert_eq!(value(&text, "perence_encoded_images_total"), 0.);
    assert!(!text.contains(&data));
    histogram(&text, "prompt_preparation", 1);
    histogram(&text, "vision_encode", 0);
    resp.abort();
}

fn input_app(cap: usize, bytes: usize, pixels: u64) -> (Router, mpsc::Receiver<Job>) {
    use perence_a100::{http::Limits, weights::Format};
    let (tx, rx) = mpsc::channel(8);
    let app = Limits::new(8, 3000)
        .unwrap()
        .with_input_limits(cap, bytes, pixels)
        .unwrap()
        .router(
            tokenizer(),
            tx,
            65536,
            8,
            std::net::Ipv4Addr::LOCALHOST.into(),
            Format::Fp8,
        );
    (app, rx)
}

#[test]
fn input_limits_keep_request_and_preparation_limits_separate() {
    use perence_a100::http::Limits;
    let limits = Limits::new(8, 5000).unwrap();
    for (tasks, bytes, pixels) in [
        (0, 2048, 16),
        (9, 2048, 16),
        (3, 1023, 128),
        (2, 65 << 20, 8),
        (1, 1024, 0),
        (1, 1024, 1 << 27),
    ] {
        assert!(limits.with_input_limits(tasks, bytes, pixels).is_err());
    }
    assert!(limits.with_input_limits(8, 64 << 20, 1 << 26).is_ok());
}

#[test]
fn detached_preparation_holds_its_own_permit_until_the_blocking_task_exits() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let (app, rx) = input_app(1, 4096, 65536);
        let (release, hold) = std::sync::mpsc::channel();
        let occupied = tokio::task::spawn_blocking(move || hold.recv());
        let mut a = Box::pin(app.clone().oneshot(chat(json!({}), &[])));
        assert!(futures_util::poll!(&mut a).is_pending());
        drop(a);
        let mut b = Box::pin(app.clone().oneshot(chat(json!({}), &[])));
        assert!(futures_util::poll!(&mut b).is_pending());
        let text = scrape(&app).await;
        assert_eq!(value(&text, "perence_max_preparing"), 1.);
        assert_eq!(value(&text, "perence_preparing_requests"), 1.);
        assert_eq!(value(&text, "perence_waiting_preparation_requests"), 1.);
        assert_eq!(value(&text, "perence_requests_in_flight"), 2.);
        drop(b);
        let text = scrape(&app).await;
        assert_eq!(value(&text, "perence_waiting_preparation_requests"), 0.);
        release.send(()).unwrap();
        occupied.await.unwrap().unwrap();
        tokio::task::spawn_blocking(|| {}).await.unwrap();
        let text = scrape(&app).await;
        histogram(&text, "preparation_wait", 2);
        histogram(&text, "prompt_preparation", 1);
        assert_eq!(value(&text, "perence_requests_in_flight"), 0.);
        assert_eq!(value(&text, "perence_preparing_requests"), 0.);
        assert_eq!(rx.capacity(), 8);
        assert_eq!(count(&text, "chat", "cancelled"), 2.);
    })
}

#[tokio::test]
async fn limits_reject_oversize_body_and_cumulative_decoded_pixels_before_submission() {
    use base64::Engine;
    let (app, mut rx) = input_app(2, 4096, 8191);
    let large = chat(
        json!({"messages":[{"role":"user","content":"a".repeat(5000)}]}),
        &[],
    );
    let response = app.clone().oneshot(large).await.unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let mut data = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(64, 64)
        .write_to(&mut data, image::ImageFormat::Png)
        .unwrap();
    let input = base64::engine::general_purpose::STANDARD.encode(data.into_inner());
    let image =
        json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{input}")}});
    let req = chat(
        json!({"messages":[{"role":"user","content":[image,image,{"type":"text","text":"A"}]}]}),
        &[],
    );
    let reply = app.clone().oneshot(req).await.unwrap();
    assert_eq!(reply.status(), StatusCode::BAD_REQUEST);
    let error = body(reply).await;
    assert!(error.contains("pixel") && !error.contains(&input));
    assert!(rx.is_empty());
    let good = chat(
        json!({"messages":[{"role":"user","content":[image,{"type":"text","text":"A"}]}]}),
        &[],
    );
    let (job, reply) = submit(&app, &mut rx, good).await;
    assert_eq!(job.images.len(), 1);
    done(&job, 0);
    assert_eq!(reply.await.unwrap().status(), StatusCode::OK);
    let text = scrape(&app).await;
    histogram(&text, "prompt_preparation", 2);
    assert_eq!(value(&text, "perence_max_request_bytes"), 4096.);
    assert_eq!(value(&text, "perence_max_source_pixels"), 8191.);
    assert_eq!(count(&text, "chat", "invalid"), 2.);
    assert_eq!(value(&text, "perence_prepared_images_total"), 1.);
}

#[tokio::test]
async fn decoded_image_budget_follows_the_gpu_job_until_clear_or_drop() {
    use base64::Engine;
    use perence_a100::{http::Limits, weights::Format};
    let (tx, mut rx) = mpsc::channel(8);
    let limits = Limits::new(8, 3000).unwrap();
    assert!(limits.with_image_budget(0).is_err());
    assert!(limits.with_image_budget((4u64 << 40) + 1).is_err());
    let app = limits.with_image_budget(64 * 64 * 3).unwrap().router(
        tokenizer(),
        tx,
        65536,
        8,
        std::net::Ipv4Addr::LOCALHOST.into(),
        Format::Fp8,
    );
    let mut data = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(64, 64)
        .write_to(&mut data, image::ImageFormat::Png)
        .unwrap();
    let raw = base64::engine::general_purpose::STANDARD.encode(data.into_inner());
    let image =
        json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{raw}")}});
    let single = || {
        chat(
            json!({"messages":[{"role":"user","content":[image,{"type":"text","text":"A"}]}]}),
            &[],
        )
    };
    let pair = chat(
        json!({"messages":[{"role":"user","content":[image,image,{"type":"text","text":"A"}]}]}),
        &[],
    );
    let reply = app.clone().oneshot(pair).await.unwrap();
    assert_eq!(reply.status(), StatusCode::BAD_REQUEST);
    assert!(body(reply).await.contains("decoded image"));
    assert!(rx.is_empty());
    let (mut first, pending) = submit(&app, &mut rx, single()).await;
    let text = scrape(&app).await;
    assert_eq!(value(&text, "perence_image_buffer_limit_bytes"), 12288.);
    assert_eq!(value(&text, "perence_image_buffer_reserved_bytes"), 12288.);
    assert_eq!(value(&text, "perence_http_body_reserved_bytes"), 0.);
    // Cancelling the network request cannot release frames held on the worker.
    pending.abort();
    let _ = pending.await;
    let busy = app.clone().oneshot(single()).await.unwrap();
    assert_eq!(busy.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(busy.headers()["retry-after"], "1");
    assert!(rx.is_empty());
    let (plain, answer) = submit(
        &app,
        &mut rx,
        chat(json!({"messages":[{"role":"user","content":"A"}]}), &[]),
    )
    .await;
    done(&plain, 0);
    assert_eq!(answer.await.unwrap().status(), StatusCode::OK);
    first.clear_images();
    first.clear_images();
    let (last, reply) = submit(&app, &mut rx, single()).await;
    drop(first);
    assert_eq!(
        value(&scrape(&app).await, "perence_image_buffer_reserved_bytes"),
        12288.
    );
    done(&last, 0);
    drop(last);
    assert_eq!(reply.await.unwrap().status(), StatusCode::OK);
    let text = scrape(&app).await;
    assert_eq!(value(&text, "perence_image_buffer_reserved_bytes"), 0.);
    assert_eq!(value(&text, "perence_image_buffer_rejections_total"), 2.);
    assert_eq!(count(&text, "chat", "overloaded"), 1.);
    assert_eq!(count(&text, "chat", "invalid"), 1.);
}

fn ws_app(max: usize, idle: u64, bytes: usize) -> (Router, mpsc::Receiver<Job>) {
    use perence_a100::{http::Limits, weights::Format};
    let (tx, rx) = mpsc::channel(8);
    let app = Limits::new(2, 5000)
        .unwrap()
        .with_websockets(max, idle, bytes)
        .unwrap()
        .router(
            tokenizer(),
            tx,
            65536,
            1,
            std::net::Ipv4Addr::LOCALHOST.into(),
            Format::Int8,
        );
    (app, rx)
}

async fn dial(app: &Router) -> Result<Socket, tokio_tungstenite::tungstenite::Error> {
    let (client, peer) = tokio::io::duplex(1 << 16);
    let target = app.clone();
    tokio::spawn(async move { axum::serve(InMemory(Some(peer)), target).await.unwrap() });
    let (mut ws, _) = tokio_tungstenite::client_async("ws://localhost/v1/realtime", client).await?;
    assert_eq!(frame(&mut ws).await["type"], "session.created");
    Ok(ws)
}

async fn released(app: &Router) {
    timeout(Duration::from_secs(2), async {
        loop {
            if value(&scrape(app).await, "perence_websocket_connections") == 0. {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
}

#[test]
fn ws_limits_validate_bounds_and_allow_disabling_realtime() {
    use perence_a100::http::Limits;
    let l = Limits::new(2, 1000).unwrap();
    assert!(l.with_websockets(0, 3000, 1024).is_ok());
    assert!(l.with_websockets(usize::MAX, 3000, 1024).is_err());
    assert!(l.with_websockets(1, 0, 1024).is_err());
    assert!(l.with_websockets(1, u64::MAX, 1024).is_err());
    assert!(l.with_websockets(1, 3000, 0).is_err());
    assert!(l.with_websockets(1, 3000, (64 << 20) + 1).is_err());
}

#[tokio::test]
async fn ws_connection_limit_is_distinct_from_active_requests_and_released() {
    use tokio_tungstenite::tungstenite::Error;
    let (app, _rx) = ws_app(1, 5000, 4096);
    let ws = dial(&app).await.unwrap();
    let status = scrape(&app).await;
    assert_eq!(value(&status, "perence_websocket_connections"), 1.);
    assert_eq!(value(&status, "perence_requests_in_flight"), 0.);
    let Err(Error::Http(err)) = dial(&app).await else {
        panic!("expected HTTP rejection")
    };
    assert_eq!(err.status().as_u16(), 429);
    assert_eq!(err.headers()["retry-after"], "1");
    assert_eq!(
        value(&scrape(&app).await, "perence_websocket_rejections_total"),
        1.
    );
    drop(ws);
    released(&app).await;
    let second = dial(&app).await.unwrap();
    drop(second);
    released(&app).await;
    let (disabled, _rx) = ws_app(0, 5000, 4096);
    assert!(matches!(dial(&disabled).await,Err(Error::Http(r)) if r.status().as_u16()==429));
}

#[tokio::test]
async fn ws_enforces_request_bytes_on_the_combined_generation_and_recovers() {
    use perence_a100::{http::Limits, weights::Format};
    let (tx, mut rx) = mpsc::channel(2);
    let app = Limits::new(2, 5000)
        .unwrap()
        .with_input_limits(1, 1024, 16384)
        .unwrap()
        .with_websockets(1, 5000, 8192)
        .unwrap()
        .router(
            tokenizer(),
            tx,
            65536,
            1,
            std::net::Ipv4Addr::LOCALHOST.into(),
            Format::Int8,
        );
    let mut ws = dial(&app).await.unwrap();
    for _ in 0..2 {
        send(&mut ws, json!({"type":"conversation.item.create","item":{"role":"user","content":"a".repeat(520)}})).await;
        assert_eq!(frame(&mut ws).await["type"], "conversation.item.created");
    }
    send(&mut ws, json!({"type":"response.create"})).await;
    assert_eq!(frame(&mut ws).await["type"], "response.created");
    tokio::select! {
        _ = rx.recv() => panic!("oversized history reached worker"),
        resp = frame(&mut ws) => {
            assert_eq!(resp["type"], "error");
            assert_eq!(resp["error"]["message"], "request body too large");
        }
    }
    let status = scrape(&app).await;
    assert_eq!(count(&status, "realtime", "invalid"), 1.);
    assert_eq!(value(&status, "perence_requests_in_flight"), 0.);
    // Updating instructions clears the old history. A small request on
    // the same socket must still be admitted.
    send(
        &mut ws,
        json!({"type":"session.update","session":{"instructions":"Brief."}}),
    )
    .await;
    assert_eq!(frame(&mut ws).await["type"], "session.updated");
    send(
        &mut ws,
        json!({"type":"conversation.item.create","item":{"role":"user","content":"Hello"}}),
    )
    .await;
    assert_eq!(frame(&mut ws).await["type"], "conversation.item.created");
    send(&mut ws, json!({"type":"response.create"})).await;
    assert_eq!(frame(&mut ws).await["type"], "response.created");
    let job = timeout(Duration::from_secs(2), rx.recv())
        .await
        .unwrap()
        .unwrap();
    done(&job, 0);
    assert_eq!(frame(&mut ws).await["type"], "response.done");
}

#[tokio::test]
async fn ws_idle_expiry_closes_and_releases_slots() {
    use futures_util::StreamExt;
    let (app, _rx) = ws_app(1, 80, 4096);
    let mut ws = dial(&app).await.unwrap();
    let msg = timeout(Duration::from_secs(2), ws.next()).await.unwrap();
    assert!(matches!(
        msg,
        Some(Ok(tokio_tungstenite::tungstenite::Message::Close(_)))
    ));
    released(&app).await;
    assert_eq!(
        value(&scrape(&app).await, "perence_websocket_idle_timeouts_total"),
        1.
    );
}

#[tokio::test]
async fn ws_session_bound_covers_retained_input_history_and_settings() {
    let (app, mut rx) = ws_app(1, 5000, 1024);
    for kind in ["buffer", "history", "settings"] {
        let mut ws = dial(&app).await.unwrap();
        let text = "a".repeat(600);
        for i in 0..2 {
            let event = match kind {
                "buffer" => json!({"type":"input_buffer.append","delta":text}),
                "history" => {
                    json!({"type":"conversation.item.create","item":{"role":"user","content":text}})
                }
                _ if i == 0 => json!({"type":"session.update","session":{"instructions":text}}),
                _ => json!({"type":"session.update","session":{"notes":text}}),
            };
            send(&mut ws, event).await;
            let resp = frame(&mut ws).await;
            if i == 0 {
                assert_ne!(resp["type"], "error");
            } else {
                assert_eq!(resp["type"], "error");
                assert_eq!(resp["error"]["code"], "session_limit");
            }
        }
        released(&app).await;
    }
    assert!(rx.try_recv().is_err());
    let status = scrape(&app).await;
    assert_eq!(value(&status, "perence_websocket_session_limits_total"), 3.);
    let mut ws = dial(&app).await.unwrap();
    for _ in 0..3 {
        send(
            &mut ws,
            json!({"type":"input_buffer.append","delta":"x".repeat(600)}),
        )
        .await;
        assert_eq!(frame(&mut ws).await["type"], "input_buffer.ack");
        send(&mut ws, json!({"type":"input_buffer.clear"})).await;
        assert_eq!(frame(&mut ws).await["type"], "input_buffer.cleared");
    }
    drop(ws);
    released(&app).await;
}

#[tokio::test]
async fn ws_slow_reader_cannot_hold_a_connection_forever() {
    let (app, _rx) = ws_app(1, 250, 1 << 20);
    let (client, peer) = tokio::io::duplex(2048);
    let target = app.clone();
    tokio::spawn(async move { axum::serve(InMemory(Some(peer)), target).await.unwrap() });
    let (mut ws, _) = tokio_tungstenite::client_async("ws://localhost/v1/realtime", client)
        .await
        .unwrap();
    assert_eq!(frame(&mut ws).await["type"], "session.created");
    send(
        &mut ws,
        json!({"type":"input_buffer.append","delta":"a","revision":"v".repeat(65536)}),
    )
    .await;
    released(&app).await;
    assert_eq!(
        value(
            &scrape(&app).await,
            "perence_websocket_write_timeouts_total"
        ),
        1.
    );
    drop(ws);
}

#[tokio::test]
async fn token_limits_are_distinct_from_pool_capacity_and_do_not_clip_explicit_requests() {
    use perence_a100::{http::Limits, weights::Format};
    let base = Limits::new(8, 3000).unwrap();
    for (capacity, context, output) in [
        (0, 0, 0),
        (1024, 0, 0),
        (1024, 1, 0),
        (1024, 1025, 1),
        (1024, 512, 513),
    ] {
        assert!(base.with_token_limits(capacity, context, output).is_err());
    }
    let (tx, mut rx) = mpsc::channel(8);
    let app = base.with_token_limits(65536, 512, 32).unwrap().router(
        tokenizer(),
        tx,
        65536,
        8,
        std::net::Ipv4Addr::LOCALHOST.into(),
        Format::Fp8,
    );
    let health: Value = serde_json::from_str(&body(query(&app, "/health").await).await).unwrap();
    assert_eq!(health["max_seq_len"], 512);
    assert_eq!(health["max_output_tokens"], 32);
    for (options, want) in [
        (json!({}), 32),
        (json!({"max_tokens":32}), 32),
        (json!({"max_tokens":999,"max_completion_tokens":2}), 2),
    ] {
        let (job, handle) = submit(&app, &mut rx, chat(options, &[])).await;
        assert_eq!(job.max_tokens, want);
        done(&job, 0);
        assert_eq!(handle.await.unwrap().status(), StatusCode::OK);
    }
    for (options, key) in [
        (json!({"max_tokens":33}), "max_tokens"),
        (
            json!({"max_tokens":4,"max_completion_tokens":33}),
            "max_tokens",
        ),
        (
            json!({"max_tokens":2,"messages":[{"role":"user","content":"hello".repeat(103)}]}),
            "context",
        ),
    ] {
        let req = chat(options, &[]);
        let result = timeout(Duration::from_secs(1), app.clone().oneshot(req))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result.status(), StatusCode::BAD_REQUEST);
        assert!(body(result).await.contains(key));
        assert!(rx.try_recv().is_err());
    }
    let warm = Request::post("/v1/prewarm")
        .body(Body::from(
            json!({
                "messages":[{"role":"user","content":"Hello"}],"tenant_id":"t","run_id":"r"
            })
            .to_string(),
        ))
        .unwrap();
    let (job, handle) = submit(&app, &mut rx, warm).await;
    assert_eq!(job.max_tokens, 0);
    done(&job, 0);
    assert_eq!(handle.await.unwrap().status(), StatusCode::OK);
    let text = scrape(&app).await;
    assert_eq!(value(&text, "perence_max_seq_len"), 512.);
    assert_eq!(value(&text, "perence_max_output_tokens"), 32.);
    assert_eq!(value(&text, "perence_output_limit_rejections_total"), 2.);
    assert_eq!(value(&text, "perence_context_limit_rejections_total"), 1.);
    assert_eq!(count(&text, "chat", "invalid"), 3.);
    assert_eq!(value(&text, "perence_requests_in_flight"), 0.);
}
