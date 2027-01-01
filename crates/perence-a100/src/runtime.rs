use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::{
    cache::{LIMIT, PAGE},
    device::Device,
    http::{Limits, serve_observed},
    serve::{Config, Worker},
    weights::{Format, hf},
};
use anyhow::{Context, Result, bail, ensure};
use qwen4_server::{json_grammar::GrammarVocab, qwen4_tokenizer::QWEN4_WIDE_SHORTLIST_MAX_TOKENS};
use tokio::{
    net::TcpListener,
    signal::unix::{SignalKind, signal},
    sync::mpsc,
};

pub fn start(format: Format) -> Result<()> {
    let start = Instant::now();
    run(start, crate::locality::bind(format), format)
}

#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn run(start: Instant, local_cpus: usize, format: Format) -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    let input = PathBuf::from(args.next().context("usage: SERVER (IMAGE TOKENIZER_DIR | HF_DIR [TOKENIZER_DIR] [--h8-cache-dir DIR | --direct-safetensors]) [--kv-dtype fp8|bf16] [--port N] [--host IP] [--admin-listen IP:PORT] [--slots N] [--prefixes N] [--capacity N] [--max-seq-len N] [--max-output-tokens N] [--chunk N] [--active-chunk N] [--legacy-scheduler] [--draft N] [--draft-model DIR] [--shortlist N] [--no-graphs] [--timings] [--max-in-flight N] [--max-preparing N] [--max-request-bytes N] [--max-buffered-bytes N] [--max-image-buffer-bytes N] [--max-source-pixels N] [--max-http-connections N] [--header-timeout-ms N] [--write-timeout-ms N] [--max-websockets N] [--ws-idle-timeout-ms N] [--ws-session-bytes N] [--queue-timeout-ms N] [--inference-timeout-ms N] [--worker-timeout-ms N] [--slo-ttft-ms N] [--slo-tpot-ms N] [--slo-gap-ms N] [--slo-duration-ms N] [--drain-timeout-ms N] [--resume-dir DIR --resume-key FILE]")?);
    let directory = input.is_dir();
    ensure!(
        !directory || format == Format::Fp8,
        "model directory requires perence-h100"
    );
    let dir = if directory && args.peek().is_none_or(|s| s.starts_with("--")) {
        input.clone()
    } else {
        PathBuf::from(args.next().context("missing tokenizer directory")?)
    };
    let mut cache_dir = None;
    let mut direct = false;
    let mut draft_model = None;
    let mut host = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let mut port = 8000u16;
    let mut admin_listen = None;
    let mut max_in_flight = None;
    let mut max_seq_len = None;
    let mut max_output_tokens = None;
    let mut max_preparing = None;
    let mut request_bytes = 64 << 20;
    let mut body_budget = 1 << 30;
    let mut image_budget = 2 << 30;
    let mut source_pixels = crate::resize::DEFAULT_SOURCE_PIXELS;
    let mut max_http = None;
    let mut header_ms = 30_000;
    let mut write_ms = 30_000;
    let mut max_websockets = None;
    let mut ws_idle_ms = 300_000;
    let mut ws_session_bytes = 64 << 20;
    let mut queue_timeout_ms = 30_000;
    let mut inference_timeout_ms = 0;
    let mut slo = crate::metrics::slo::Limits::default();
    let mut worker_timeout_ms = 120_000;
    let mut drain_timeout_ms = 30_000;
    let mut chunk = 8192;
    let mut automatic_schedule = true;
    let mut shortlist = QWEN4_WIDE_SHORTLIST_MAX_TOKENS;
    let mut graphs = true;
    let official = directory || format.official(&input)?;
    let mut cache = format.cache(official.then_some("bf16"))?;
    let mut dir_resume = None;
    let mut key_resume = None;
    let mut cfg = Config {
        format,
        slots: 64,
        prefixes: 12,
        capacity: LIMIT,
        steps: official.then_some(0),
        active_chunk: None,
        timings: false,
    };
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .with_context(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--h8-cache-dir" => cache_dir = Some(PathBuf::from(value()?)),
            "--direct-safetensors" => direct = true,
            "--draft-model" => draft_model = Some(PathBuf::from(value()?)),
            "--kv-dtype" => cache = format.cache(Some(&value()?))?,
            "--host" => host = value()?.parse()?,
            "--port" => port = value()?.parse()?,
            "--admin-listen" => admin_listen = Some(value()?.parse::<SocketAddr>()?),
            "--slots" => cfg.slots = value()?.parse()?,
            "--max-seq-len" => max_seq_len = Some(value()?.parse()?),
            "--max-output-tokens" => max_output_tokens = Some(value()?.parse()?),
            "--max-in-flight" => max_in_flight = Some(value()?.parse()?),
            "--max-preparing" => max_preparing = Some(value()?.parse()?),
            "--max-request-bytes" => request_bytes = value()?.parse()?,
            "--max-buffered-bytes" => body_budget = value()?.parse()?,
            "--max-image-buffer-bytes" => image_budget = value()?.parse()?,
            "--max-source-pixels" => source_pixels = value()?.parse()?,
            "--max-http-connections" => max_http = Some(value()?.parse()?),
            "--header-timeout-ms" => header_ms = value()?.parse()?,
            "--write-timeout-ms" => write_ms = value()?.parse()?,
            "--max-websockets" => max_websockets = Some(value()?.parse()?),
            "--ws-idle-timeout-ms" => ws_idle_ms = value()?.parse()?,
            "--ws-session-bytes" => ws_session_bytes = value()?.parse()?,
            "--queue-timeout-ms" => queue_timeout_ms = value()?.parse()?,
            "--inference-timeout-ms" => inference_timeout_ms = value()?.parse()?,
            "--worker-timeout-ms" => worker_timeout_ms = value()?.parse()?,
            "--slo-ttft-ms" => slo.ttft = Duration::from_millis(value()?.parse()?),
            "--slo-tpot-ms" => slo.tpot = Duration::from_millis(value()?.parse()?),
            "--slo-gap-ms" => slo.gap = Duration::from_millis(value()?.parse()?),
            "--slo-duration-ms" => slo.duration = Duration::from_millis(value()?.parse()?),
            "--drain-timeout-ms" => drain_timeout_ms = value()?.parse()?,
            "--prefixes" => cfg.prefixes = value()?.parse()?,
            "--capacity" => cfg.capacity = value()?.parse()?,
            "--chunk" => chunk = value()?.parse()?,
            "--legacy-scheduler" => automatic_schedule = false,
            "--active-chunk" => cfg.active_chunk = Some(value()?.parse()?),
            "--draft" => cfg.steps = Some(value()?.parse()?),
            "--shortlist" => shortlist = value()?.parse()?,
            "--no-graphs" => graphs = false,
            "--resume-dir" => dir_resume = Some(PathBuf::from(value()?)),
            "--resume-key" => key_resume = Some(PathBuf::from(value()?)),
            "--timings" => cfg.timings = true,
            _ => bail!("unknown flag {flag}"),
        }
    }
    ensure!(
        dir_resume.is_some() == key_resume.is_some()
            && (dir_resume.is_none() || (format == Format::Fp8 && cfg.prefixes > 0)),
        "restart requires an H100 prefix cache, --resume-dir and --resume-key"
    );
    ensure!(
        (1..=64).contains(&cfg.slots)
            && cfg.prefixes <= 64
            && cfg.steps.is_none_or(|n| n <= 7)
            && cfg.active_chunk.is_none_or(|v| (1..=chunk).contains(&v))
            && (cfg.slots * PAGE..=LIMIT).contains(&cfg.capacity)
            && cfg.capacity.is_multiple_of(PAGE)
            && (cfg.steps == Some(0) || cfg.slots * 8 <= chunk)
            && (shortlist == 0 || (32..=248320).contains(&shortlist)),
        "invalid slot, context, chunk or draft settings"
    );
    let max_in_flight = max_in_flight.unwrap_or(cfg.slots * 5);
    let max_seq_len = max_seq_len.unwrap_or(cfg.capacity);
    let max_output_tokens = max_output_tokens.unwrap_or(max_seq_len);
    let limits = Limits::new(max_in_flight, queue_timeout_ms)?
        .with_token_limits(cfg.capacity, max_seq_len, max_output_tokens)?
        .with_input_limits(
            max_preparing.unwrap_or(max_in_flight.min(16)),
            request_bytes,
            source_pixels,
        )?
        .with_body_budget(body_budget)?
        .with_image_budget(image_budget)?
        .with_http(
            max_http.unwrap_or((max_in_flight * 2).clamp(256, 65536)),
            header_ms,
            write_ms,
        )?
        .with_websockets(
            max_websockets.unwrap_or(max_in_flight),
            ws_idle_ms,
            ws_session_bytes,
        )?
        .with_inference_timeout(inference_timeout_ms)?
        .with_worker_timeout(worker_timeout_ms)?;
    ensure!(
        (1..=86_400_000).contains(&drain_timeout_ms),
        "drain-timeout-ms must be in 1..=86400000"
    );
    let drain_timeout = std::time::Duration::from_millis(drain_timeout_ms);
    let draft = cfg.steps != Some(0);
    if draft_model.is_some() {
        ensure!(direct && directory, "DFlash2 requires --direct-safetensors");
        ensure!(draft, "DFlash2 requires --draft 1..7");
        ensure!(shortlist == 0, "DFlash2 requires --shortlist 0");
    } else {
        ensure!(
            !official || !draft,
            "official FP8 image contains only the target, use --draft 0"
        );
    }
    // Reject a missing tokenizer or an incompatible CLI before starting a large pack.
    ensure!(
        !direct || (directory && cache_dir.is_none()),
        "--direct-safetensors requires HF_DIR without --h8-cache-dir"
    );
    ensure!(
        !direct || dir_resume.is_none(),
        "session restart requires a packed weight image"
    );
    let loaded = (directory && !direct)
        .then(|| hf::tokenizer(&dir))
        .transpose()?;
    let image = if direct {
        input
    } else {
        hf::resolve(&input, cache_dir)?
    };
    let resume = dir_resume
        .zip(key_resume)
        .map(|(dir, key)| (dir, key, image.clone()));
    let prepared = std::thread::spawn(move || -> Result<_> {
        let tok = Arc::new(match loaded {
            Some(tok) => tok,
            None => hf::tokenizer(&dir)?,
        });
        let list = if draft && shortlist == QWEN4_WIDE_SHORTLIST_MAX_TOKENS {
            tok.build_qwen4_wide_shortlist()
        } else if draft && shortlist > 0 {
            tok.build_english_json_shortlist(shortlist)
        } else {
            Vec::new()
        };
        let vocab = GrammarVocab::from_tokenizer(&tok).index_prefixes();
        let vault = resume
            .map(|(dir, key, path)| -> Result<_> {
                let t = Instant::now();
                let digest = format.open(&path)?.digest();
                let mut v = crate::resume::Vault::open(&dir, &key, digest, cache, draft)?;
                v.stage()?;
                eprintln!("session_read_ms={:.3}", t.elapsed().as_secs_f64() * 1e3);
                Ok(v)
            })
            .transpose()?;
        Ok((tok, vocab, list, vault))
    });
    let mut dev = Device::open_with_draft(
        &image,
        cfg.slots + cfg.prefixes,
        cfg.capacity,
        chunk,
        graphs,
        draft,
        (format, cache, draft_model.as_deref()),
    )?;
    let (tok, vocab, mut list, mut vault) =
        prepared.join().ok().context("tokenizer thread failed")??;
    if !list.is_empty() {
        dev.set_shortlist(&list)?;
        list.sort_unstable();
    }
    let listener = TcpListener::bind((host, port)).await?;
    let admin = if let Some(addr) = admin_listen {
        let admin = TcpListener::bind(addr)
            .await
            .context("bind admin listener")?;
        eprintln!(
            "admin_bind={} health_and_metrics_only=true",
            admin.local_addr()?
        );
        Some(admin)
    } else {
        None
    };
    let (tx, rx) = mpsc::channel(cfg.slots * 4);
    let mut term = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    let bytes = dev.bytes;
    let kv_reserved = dev.kv_reserved;
    let index_reserved = dev.index_reserved;
    let list_len = list.len();
    let mut worker = Worker::new(dev, tok.clone(), vocab, list, cfg);
    let schedule = worker.configure_schedule(automatic_schedule);
    if let Some(v) = &mut vault {
        let t = Instant::now();
        let count = worker.restore(v)?;
        eprintln!(
            "sessions_restored={count} duration_ms={:.3}",
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    let ready = Instant::now();
    worker
        .metrics
        .slo
        .limits
        .set(slo)
        .map_err(|_| anyhow::anyhow!("latency objectives already initialized"))?;
    worker
        .metrics
        .runtime
        .set(crate::metrics::RuntimeInfo {
            format,
            official,
            kv: cache,
            schedule,
            steps: cfg.steps,
            direct,
            graphs,
            chunk,
            active_chunk: cfg.active_chunk,
            prefixes: cfg.prefixes,
            started: start,
            ready,
            drain: drain_timeout,
        })
        .map_err(|_| anyhow::anyhow!("runtime metrics already initialized"))?;
    eprintln!(
        "ready_s={:.6} device_bytes={} kv_reserved_bytes={} index_reserved_bytes={} bind={} slots={} capacity={} chunk={} active_chunk={} draft={} shortlist={} graphs={} local_cpus={local_cpus} format={format:?} kv={cache:?} scheduler={schedule:?}",
        ready.duration_since(start).as_secs_f64(),
        bytes,
        kv_reserved,
        index_reserved,
        listener.local_addr()?,
        cfg.slots,
        cfg.capacity,
        chunk,
        cfg.active_chunk
            .map_or_else(|| "auto".to_owned(), |v| v.to_string()),
        cfg.steps
            .map_or_else(|| "auto".to_owned(), |k| k.to_string()),
        list_len,
        graphs
    );
    let metrics = worker.metrics.clone();
    let server = tokio::spawn(serve_observed(
        (listener, admin),
        tok,
        tx,
        cfg.capacity,
        cfg.slots,
        format,
        (metrics.clone(), limits),
    ));
    let shutdown = async {
        tokio::select! {
            _ = term.recv() => {},
            _ = interrupt.recv() => {},
        }
    };
    crate::shutdown::supervise(worker.run(rx), server, shutdown, &metrics, drain_timeout).await?;
    if let Some(v) = vault {
        let t = Instant::now();
        let count = worker.save(&v)?;
        eprintln!(
            "sessions_saved={count} duration_ms={:.3}",
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    Ok(())
}
