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
    assert!(job.response.send(Event::Token(45)).is_err());
    assert!(job.response.send(Event::Token(45)).is_err());
    assert!(body(response).await.contains("response reader fell behind"));
    let text = scrape(&app).await;
    assert_eq!(value(&text, "perence_stalled_responses_total"), 1.);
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
