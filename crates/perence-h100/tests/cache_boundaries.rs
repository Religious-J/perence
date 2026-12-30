#![cfg(feature = "hopper")]

use anyhow::{Result, ensure};
use perence_a100::{
    cache::{PAGE, Row},
    device::{Device, Output},
    policy::Prefixes,
    weights::Format,
};
use qwen4_core::VOCAB_SIZE;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::time::Instant;

fn ids(n: usize, salt: usize) -> Vec<i32> {
    (0..n).map(|i| ((i * 1433 + salt * 719 + 43) % 198871) as i32).collect()
}

fn rows(tokens: &[i32], slot: usize, begin: usize, end: usize) -> Result<Vec<Row>> {
    (begin..end).map(|i| Row::from_history(slot, tokens, i)).collect()
}

fn exact(actual: &[f32], expected: &[f32]) -> Result<()> {
    ensure!(actual.len() == expected.len());
    for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
        ensure!(x.is_finite() && x.to_bits() == y.to_bits(), "mismatch at {i}: {x} vs {y}");
    }
    Ok(())
}

fn record(out: &mut impl Write, dev: &Device, n: usize) -> Result<()> {
    ensure!(dev.logits.len() == n * VOCAB_SIZE);
    ensure!(dev.logits.iter().all(|x| x.is_finite()));
    let bytes: Vec<u8> = dev.logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    out.write_all(&bytes)?;
    Ok(())
}

fn check_rank(dev: &mut Device, input: &[Row], draft: bool, scores: &[f32], ranked: bool) -> Result<()> {
    let output = if ranked {
        dev.rules.unmasked(1.0, 1);
        Output::Ranked
    } else {
        Output::Greedy
    };
    dev.prefill(input, output, draft, true, &|_| false)?;
    let mut ids: Vec<_> = (0..scores.len()).collect();
    let rank = |&a: &usize, &b: &usize| scores[b].total_cmp(&scores[a]).then(a.cmp(&b));
    ids.select_nth_unstable_by(32, rank);
    ids[..32].sort_unstable_by(rank);
    if ranked {
        ensure!(dev.ranked.len() == 1);
        for (j, &id) in ids.iter().take(32).enumerate() {
            ensure!(dev.ranked[0].ids[j] == id as i32);
            ensure!(dev.ranked[0].scores[j].to_bits() == scores[id].to_bits());
        }
    } else {
        ensure!(dev.picks.len() == 1 && dev.picks[0] == ids[0] as i32);
    }
    dev.replay(*input.last().unwrap(), Output::Logits)?;
    exact(&dev.logits, scores)
}

fn graph_against_eager(dev: &mut Device, draft: bool, out: &mut impl Write) -> Result<()> {
    // Both use len=2304, mode, batch, stride=1024 and output size 1.
    // Only start=0 permits the dense prefix. Alternate page tables and salts.
    let free = dev.available();
    let seed = ids(128, 17);
    dev.prefill(&rows(&seed, 3, 0, 128)?, Output::None, draft, true, &|_| false)?;
    for round in 0..12 {
        let start = (round % 2) * 128;
        let end = start + 2304;
        let mut tokens = ids(end, round + 91);
        if start != 0 {
            tokens[..128].copy_from_slice(&seed);
            dev.fork(3, 0)?;
            dev.fork(3, 1)?;
        }
        // prefill() passes a cancel callback for >=256 rows and bypasses graphs.
        // step() with this shape can record and replay the graph.
        dev.prefill(&rows(&tokens, 0, start, end)?, Output::Logits, draft, false, &|_| false)?;
        let expected = dev.logits.clone();
        dev.step(&rows(&tokens, 1, start, end)?, 2304, Output::Logits, false)?;
        exact(&dev.logits, &expected)?;
        record(out, dev, 1)?;
        dev.clear(1)?;
        dev.clear(0)?;
    }
    dev.clear(3)?;
    ensure!(dev.available() == free);
    Ok(())
}

fn check_forks(dev: &mut Device, draft: bool, out: &mut impl Write) -> Result<()> {
    let free = dev.available();
    let mut cache = Prefixes::new(3, 1);
    let scope = "h20-boundary";
    for (i, (n, extra)) in [
        (96usize, 97usize), (97, 128), (255, 241), (256, 240), (1024, 1025),
        (1025, 1024), (2048, 240), (2051, 241), (2052, 256), (4095, 241),
        (4096, 256), (4097, 4097), (8191, 1024), (8192, 128),
        (32768, 241), (32768, 256), (32768, 8192),
    ].into_iter().enumerate() {
        let tokens = ids(n + extra + 4, i + 43);
        let save_only = i % 2 == 1;
        let mut begin = 0;
        while begin < n {
            let end = (begin + 8192).min(n);
            let last = end == n;
            let mode = if last && !save_only { Output::Logits } else { Output::None };
            dev.prefill(&rows(&tokens, 0, begin, end)?, mode, draft && last, last, &|_| false)?;
            begin = end;
        }
        let original = if save_only { None } else { Some(dev.logits.clone()) };
        dev.fork(0, 3)?;
        cache.insert(3, scope, None, &tokens[..n], None);
        dev.clear(0)?;
        let pages = n.div_ceil(PAGE);
        let tail = usize::from(!n.is_multiple_of(PAGE));
        ensure!(dev.available() + pages * PAGE == free);
        ensure!(cache.probe("other", None, &tokens, Instant::now()).hit.is_none());
        ensure!(cache.probe(scope, Some([1; 32]), &tokens, Instant::now()).hit.is_none());
        ensure!(cache.probe(scope, None, &tokens, Instant::now()).hit == Some((3, n)));
        dev.replay(Row::from_history(3, &tokens, n - 1)?, Output::Logits)?;
        if let Some(expected) = original {
            exact(&dev.logits, &expected)?;
        }
        let saved = dev.logits.clone();
        record(out, dev, 1)?;
        dev.fork(3, 1)?;
        dev.fork(3, 2)?;
        ensure!(dev.available() + (pages + 2 * tail) * PAGE == free);
        let end = n + extra;
        let canonical = rows(&tokens, 1, n, end)?;
        dev.prefill(&canonical, Output::Logits, draft, true, &|_| false)?;
        let expected = dev.logits.clone();
        record(out, dev, 1)?;
        dev.replay(canonical[extra - 1], Output::Logits)?;
        exact(&dev.logits, &expected)?;
        if draft {
            let next = rows(&tokens, 1, end, end + 4)?;
            dev.propose(&next[..1], 3, false, None)?;
            ensure!(dev.proposals.tokens.len() == 3);
            for id in &dev.proposals.tokens {
                out.write_all(&id.to_le_bytes())?;
            }
            dev.verify(&next, 4, Output::Logits)?;
            record(out, dev, 4)?;
            dev.commit(&[2])?;
            dev.step(&next[2..3], 1, Output::Logits, true)?;
            record(out, dev, 1)?;
        }
        dev.clear(1)?;
        // Recycle the first branch and overwrite a distinct mutable tail.
        dev.fork(3, 1)?;
        let mut changed = tokens.clone();
        for t in &mut changed[n..end] {
            *t = (*t + 877) % 198871;
        }
        dev.prefill(&rows(&changed, 1, n, end)?, Output::Logits, draft, false, &|_| false)?;
        record(out, dev, 1)?;
        check_rank(dev, &rows(&tokens, 2, n, end)?, draft, &expected, i % 2 == 0)?;
        dev.replay(Row::from_history(3, &tokens, n - 1)?, Output::Logits)?;
        exact(&dev.logits, &saved)?;
        for slot in [1, 2] {
            dev.clear(slot)?;
        }
        ensure!(cache.evict() == Some(3));
        dev.clear(3)?;
        ensure!(dev.available() == free);
        eprintln!("prefix={n} suffix={extra} save_only={save_only} clone_and_replay=exact");
    }
    Ok(())
}

fn cancelled_tail(dev: &mut Device, draft: bool) -> Result<()> {
    let free = dev.available();
    let input = rows(&ids(4097, 1), 0, 0, 4097)?;
    for (output, save) in [(Output::None, false), (Output::None, true), (Output::Logits, true)] {
        let stopped = dev.prefill(&input, output, draft, save, &|layer| layer == 40)?;
        ensure!(stopped == Some(40));
        ensure!(dev.position(0) == 0 && dev.available() == free);
        ensure!(dev.replay(input[4096], Output::Logits).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "full-weight cache and graph regression on an isolated Hopper GPU"]
fn cache_and_graphs() -> Result<()> {
    let checkpoint = PathBuf::from(std::env::var("H100_CHECKPOINT")?).join("qwen.h8");
    let format = Format::Fp8;
    let cache = format.cache(std::env::var("PERENCE_TEST_CACHE").ok().as_deref())?;
    let graph = !matches!(std::env::var("PERENCE_H20_GRAPH_TEST").as_deref(), Ok("0"));
    let draft = !matches!(std::env::var("PERENCE_H20_DRAFT_TEST").as_deref(), Ok("0"));
    let mut dev = Device::open_for(&checkpoint, 5, 65536, 8192, graph, draft, (format, cache))?;
    let output: Box<dyn Write> = if let Some(path) = std::env::var_os("PERENCE_H20_CACHE_SNAPSHOT") {
        Box::new(OpenOptions::new().create_new(true).write(true).mode(0o600).open(path)?)
    } else {
        Box::new(std::io::sink())
    };
    let mut writer = BufWriter::new(output);
    cancelled_tail(&mut dev, draft)?;
    graph_against_eager(&mut dev, draft, &mut writer)?;
    check_forks(&mut dev, draft, &mut writer)?;
    writer.flush()?;
    let score_rows = 12 + 17 * if draft { 8 } else { 3 };
    eprintln!("score_rows={score_rows} graph={graph} draft={draft} cache={cache:?}");
    Ok(())
}
