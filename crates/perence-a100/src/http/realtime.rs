use std::{sync::Arc, time::Duration};

use axum::{
    extract::{
        State,
        ws::{Message as Frame, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, HeaderValue},
    response::Response,
};
use futures_util::{SinkExt, StreamExt, future::BoxFuture, stream::SplitSink};
use qwen4_server::ws_prefill::stable_draft_prefix;
use serde_json::{Value, json};
use zeroize::Zeroize;

use super::{
    Event, Input,
    output::{Message, next_id},
    request::{Server, retention},
};
use crate::metrics::{Operation, Outcome, Sockets};

struct Writer {
    sink: SplitSink<WebSocket, Frame>,
    timeout: Duration,
    sockets: Arc<Sockets>,
}

impl Writer {
    async fn frame(&mut self, message: Frame) -> Result<(), String> {
        match tokio::time::timeout(self.timeout, self.sink.send(message)).await {
            Ok(result) => result.map_err(|e| e.to_string()),
            Err(_) => {
                self.sockets.blocked();
                Err("realtime write timed out".into())
            }
        }
    }
}

type Draft = BoxFuture<'static, Option<usize>>;

pub(super) async fn upgrade(
    ws: WebSocketUpgrade,
    State(server): State<Arc<Server>>,
    headers: HeaderMap,
) -> Response {
    if !server.ready() {
        return super::unavailable();
    }
    let Some(lease) = server.metrics.sockets.acquire(server.limits.max_websockets) else {
        return super::admission::Rejection::Overloaded.response();
    };
    let limit = server.limits.ws_session_bytes;
    ws.max_message_size(limit)
        .max_frame_size(limit)
        .on_upgrade(move |socket| async move {
            let _lease = lease;
            let _ = run(socket, server, headers).await;
        })
}

async fn send(sink: &mut Writer, data: Value) -> Result<(), String> {
    sink.frame(Frame::Text(data.to_string().into())).await
}

fn merge(dst: &mut Value, change: &Value) {
    if let Some(fields) = change.as_object() {
        for (name, value) in fields {
            if name == "max_output_tokens" {
                dst["max_completion_tokens"] = value.clone();
            } else {
                dst[name] = value.clone();
            }
        }
    }
}

struct Session {
    headers: HeaderMap,
    config: Value,
    history: Vec<Value>,
    history_bytes: usize,
    config_bytes: usize,
    input: String,
    draft: Option<Draft>,
    warmed: usize,
}

// Account for the payload and JSON values, including arrays of small items.
// This is a session budget, not an estimate of allocator or TLS overhead.
fn retained(value: &Value) -> usize {
    std::mem::size_of::<Value>()
        + match value {
            Value::String(text) => text.len(),
            Value::Array(items) => items.iter().map(retained).sum(),
            Value::Object(fields) => fields
                .iter()
                .map(|(key, item)| std::mem::size_of::<String>() + key.len() + retained(item))
                .sum(),
            _ => 0,
        }
}

fn clear_value(v: &mut Value) {
    match v {
        Value::String(s) => s.zeroize(),
        Value::Array(a) => a.iter_mut().for_each(clear_value),
        Value::Object(o) => o.values_mut().for_each(clear_value),
        _ => {}
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.input.zeroize();
        self.history.iter_mut().for_each(clear_value);
        clear_value(&mut self.config);
    }
}

impl Session {
    fn new(mut headers: HeaderMap) -> Self {
        headers.entry("x-perence-run-id").or_insert_with(|| {
            HeaderValue::from_str(&format!("ws-{}", next_id())).expect("valid run id")
        });
        Self {
            headers,
            config: json!({}),
            history: vec![],
            history_bytes: 0,
            config_bytes: std::mem::size_of::<Value>(),
            input: String::new(),
            draft: None,
            warmed: 0,
        }
    }

    fn record(&mut self, item: Value) {
        self.history_bytes += retained(&item);
        self.history.push(item);
    }

    fn fits(&self, limit: usize) -> bool {
        self.history.len() <= 4096
            && self.history_bytes + self.config_bytes + self.input.len() <= limit
    }

    fn body(&self, change: &Value, partial: Option<&str>) -> Value {
        let mut req = self.config.clone();
        merge(&mut req, change);
        if self.config["store"] == false
            || retention(&self.config["prompt_cache_retention"]) == Some(0)
        {
            req["store"] = Value::Bool(false);
        }
        let mut messages = Vec::new();
        if let Some(system) = req["instructions"].as_str().filter(|s| !s.is_empty()) {
            messages.push(json!({"role":"system","content":system}));
        }
        messages.extend(self.history.iter().cloned());
        if let Some(text) = partial {
            messages.push(json!({"role":"user","content":text}));
            req["response_format"] = Value::Null;
        }
        req["messages"] = Value::Array(messages);
        req
    }

    fn edit(&mut self, s: Arc<Server>) {
        self.draft = None;
        if self.config["live_typing"]["enabled"] != true {
            return;
        }
        let prefix = stable_draft_prefix(&self.input, false);
        if prefix.len() < 16 {
            return;
        }
        let body = self.body(&Value::Null, Some(prefix));
        let headers = self.headers.clone();
        self.draft = Some(Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(35)).await;
            let (mut output, request, count) = s
                .admit(Operation::Prewarm, Input::WebSocket(headers, body))
                .await
                .ok()?;
            loop {
                let ev = match output.receive().await {
                    Ok(Some(event)) => event,
                    Ok(None) => break,
                    Err(failure) => {
                        request.finish(failure.outcome());
                        return None;
                    }
                };
                match ev {
                    Event::Done { cached_tokens, .. } => {
                        request.finish(Outcome::Success);
                        return Some(count.saturating_sub(cached_tokens));
                    }
                    Event::Error(_) => {
                        request.finish(Outcome::Error);
                        return None;
                    }
                    _ => {}
                }
            }
            request.finish(Outcome::Unavailable);
            None
        }));
    }

    fn reset_draft(&mut self) {
        self.input.zeroize();
        self.draft = None;
        self.warmed = 0;
    }

    fn input_event(&mut self, frame: &Value, s: Arc<Server>) -> Result<Value, String> {
        let revision = &frame["revision"];
        let kind = frame["type"].as_str().unwrap_or("");
        let (name, mode) = kind.split_once('.').ok_or("missing buffer action")?;
        match mode {
            "append" => {
                let delta = frame["delta"].as_str().ok_or("expected input delta")?;
                self.input.push_str(delta);
                self.edit(s);
            }
            "set" => {
                let text = frame["text"].as_str().ok_or("expected input text")?;
                self.input.zeroize();
                self.input.push_str(text);
                self.edit(s);
            }
            "clear" => {
                let discarded = self.warmed;
                self.reset_draft();
                return Ok(
                    json!({"type":format!("{name}.cleared"),"revision":revision,"discarded_prefill_tokens":discarded}),
                );
            }
            "commit" => {
                let text = frame["text"].as_str().unwrap_or(&self.input);
                if text.is_empty() {
                    return Err("cannot commit empty text".into());
                }
                self.record(json!({"role":"user","content":text}));
                self.reset_draft();
                return Ok(json!({"type":format!("{name}.committed"),"revision":revision}));
            }
            _ => return Err("unknown input buffer action".into()),
        }
        Ok(json!({"type":format!("{name}.ack"),"revision":revision}))
    }
}

async fn respond(
    sink: &mut Writer,
    s: Arc<Server>,
    headers: HeaderMap,
    body: Value,
    id: &str,
) -> Result<Value, String> {
    let (mut generation, request, _) = s
        .admit(Operation::Realtime, Input::WebSocket(headers, body))
        .await
        .map_err(|e| e.message().to_owned())?;
    generation.request = Some(request);
    let mut result = Message::default();
    loop {
        let step = generation
            .next()
            .await
            .map_err(|failure| failure.message())?;
        let delta = step.parsed;
        for (ty, text) in [
            ("response.reasoning_text.delta", &delta.reasoning_content),
            ("response.output_text.delta", &delta.content),
        ] {
            if !text.is_empty() {
                send(sink, json!({"type":ty,"response_id":id,"delta":text})).await?;
            }
        }
        for d in &delta.tool_call_deltas {
            send(
                sink,
                json!({"type":"response.function_call_arguments.delta","response_id":id,
                "output_index":d.index,"call_id":d.id,"name":d.name,"delta":d.arguments_delta}),
            )
            .await?;
        }
        for call in &delta.tool_calls {
            send(
                sink,
                json!({"type":"response.function_call_arguments.done","response_id":id,
                "call_id":call.id,"name":call.name,"arguments":call.arguments_json}),
            )
            .await?;
        }
        result.push(delta);
        if let Some(reason) = step.finish {
            let status = if reason == "cancelled" {
                "cancelled"
            } else {
                "completed"
            };
            let mut usage = generation.usage();
            for (into, from) in [
                ("input_tokens", "prompt_tokens"),
                ("output_tokens", "completion_tokens"),
                ("input_tokens_details", "prompt_tokens_details"),
                ("output_tokens_details", "completion_tokens_details"),
            ] {
                usage[into] = usage[from].take();
                usage
                    .as_object_mut()
                    .expect("usage is an object")
                    .remove(from);
            }
            send(
                sink,
                json!({"type":"response.done","response":{"id":id,"status":status,
                "finish_reason":reason,"usage":usage}}),
            )
            .await?;
            return Ok(result.into_json());
        }
    }
}

async fn run(socket: WebSocket, s: Arc<Server>, headers: HeaderMap) -> Result<(), String> {
    let (sink, mut rx) = socket.split();
    let mut tx = Writer {
        sink,
        timeout: s.limits.ws_idle.min(Duration::from_secs(10)),
        sockets: s.metrics.sockets.clone(),
    };
    let mut session = Session::new(headers);
    send(
        &mut tx,
        json!({"type":"session.created","capabilities":["live_typing","response.cancel","tools"]}),
    )
    .await?;
    loop {
        let message = tokio::select! {
            biased;
            _=s.metrics.draining()=>break,
            inbound=tokio::time::timeout(s.limits.ws_idle, rx.next())=>match inbound {
                Ok(frame) => frame,
                Err(_) => {
                    s.metrics.sockets.expired();
                    tx.frame(Frame::Close(None)).await?;
                    break
                }
            },
            warmed=async{session.draft.as_mut().expect("pending").await},if session.draft.is_some()=>{
                session.draft=None;
                if let Some(count)=warmed{ session.warmed+=count; }
                continue
            }
        };
        let text = match message {
            None | Some(Err(_)) | Some(Ok(Frame::Close(_))) => break,
            Some(Ok(Frame::Text(t))) => t,
            _ => continue,
        };
        let msg: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) => {
                send(
                    &mut tx,
                    json!({"type":"error","error":{"message":"expected a JSON event"}}),
                )
                .await?;
                continue;
            }
        };
        let reply = match msg["type"].as_str().unwrap_or("") {
            "session.update" => {
                let config = &msg["session"];
                session.draft = None;
                if config.get("instructions").is_some()
                    && config["instructions"] != session.config["instructions"]
                {
                    session.history.iter_mut().for_each(clear_value);
                    session.history.clear();
                    session.history_bytes = 0;
                    session.reset_draft();
                }
                merge(&mut session.config, config);
                session.config_bytes = retained(&session.config);
                Ok(json!({"type":"session.updated"}))
            }
            kind if kind.starts_with("input_buffer.") || kind.starts_with("input_text_buffer.") => {
                session.input_event(&msg, s.clone())
            }
            "conversation.item.create" => {
                let mut item = msg["item"].clone();
                if item["type"] == "function_call_output" {
                    item = json!({"role":"tool","tool_call_id":item["call_id"],"content":item["output"]});
                }
                if item.get("role").is_none() {
                    Err("expected a message role".into())
                } else {
                    session.record(item);
                    Ok(json!({"type":"conversation.item.created"}))
                }
            }
            "response.create" => {
                let id = format!("resp-{}", next_id());
                session.draft = None;
                let body = session.body(&msg["response"], None);
                send(
                    &mut tx,
                    json!({"type":"response.created","response":{"id":id,"status":"in_progress"}}),
                )
                .await?;
                let reply = {
                    let pending = respond(&mut tx, s.clone(), session.headers.clone(), body, &id);
                    tokio::pin!(pending);
                    loop {
                        tokio::select! {
                            biased;
                            inbound=rx.next()=>match inbound {
                                None|Some(Err(_))|Some(Ok(Frame::Close(_)))=>return Ok(()),
                                Some(Ok(Frame::Text(t)))=>{
                                    if let Ok(event)=serde_json::from_str::<Value>(&t) &&
                                        event["type"]=="response.cancel" &&
                                        event.get("response_id").is_none_or(|v|v.as_str()==Some(id.as_str()))
                                    {break None}
                                }
                                _=>{}
                            },
                            result=&mut pending=>break Some(result)
                        }
                    }
                };
                match reply {
                    None => Ok(
                        json!({"type":"response.done","response":{"id":id,"status":"cancelled"}}),
                    ),
                    Some(Err(e)) => Err(e),
                    Some(Ok(message)) => {
                        session.record(message);
                        if session.fits(s.limits.ws_session_bytes) {
                            continue;
                        }
                        Err("session limit exceeded".into())
                    }
                }
            }
            _ => Err("unsupported event".into()),
        };
        if !session.fits(s.limits.ws_session_bytes) {
            s.metrics.sockets.overflow();
            send(
                &mut tx,
                json!({"type":"error","error":{"code":"session_limit",
                "message":"realtime session capacity exhausted"}}),
            )
            .await?;
            tx.frame(Frame::Close(None)).await?;
            break;
        }
        let frame = reply.unwrap_or_else(|msg| json!({"type":"error","error":{"message":msg}}));
        send(&mut tx, frame).await?;
    }
    Ok(())
}
