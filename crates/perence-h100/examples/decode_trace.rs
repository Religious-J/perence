// Replay the same 32 token histories on both engines. Time the complete
// synchronous forward step, including PLE, LM head and device-to-host argmax.
use anyhow::{Result, ensure};
use perence_a100::{
    cache::Row,
    device::{Device, Output},
    weights::Format,
};
use std::{env, fs, path::Path, time::Instant};

#[link(name = "cudart")]
unsafe extern "C" {
    fn cudaProfilerStart() -> i32;
    fn cudaProfilerStop() -> i32;
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(args.len() == 3, "decode_trace IMAGE HISTORIES");
    let seqs: Vec<Vec<i32>> = serde_json::from_slice(&fs::read(&args[2])?)?;
    ensure!(seqs.len() == 32 && seqs.iter().all(|v| v.len() == 1152));
    let format = Format::Fp8;
    let mut dev = Device::open_for(
        Path::new(&args[1]),
        32,
        65536,
        2048,
        true,
        false,
        (format, format.cache(Some("bf16"))?),
    )?;
    let repeats: i32 = env::var("REPEATS").unwrap_or_else(|_| "4".into()).parse()?;
    let profile = env::var_os("CAPTURE").is_some();
    let batch = env::var("BATCH")
        .unwrap_or_else(|_| "1".into())
        .parse::<usize>()?;
    ensure!((1..=32).contains(&batch));
    {
        for trial in -1..repeats {
            let mut prefill_us = vec![];
            let mut decode_us = vec![];
            let mut picks = vec![];
            for (slot, seq) in seqs[..batch].iter().enumerate() {
                let rows = (0..1024)
                    .map(|p| Row::from_history(slot, seq, p))
                    .collect::<Result<Vec<_>>>()?;
                let start = Instant::now();
                dev.step(&rows, rows.len(), Output::Greedy, false)?;
                prefill_us.push(start.elapsed().as_secs_f64() * 1e6);
                picks.push(dev.picks[0]);
            }
            let mut rows = Vec::with_capacity(batch);
            for pos in 1024..1151 {
                rows.clear();
                for (slot, seq) in seqs[..batch].iter().enumerate() {
                    rows.push(Row::from_history(slot, seq, pos)?);
                }
                if profile && trial == 0 && pos == 1088 {
                    ensure!(unsafe { cudaProfilerStart() } == 0);
                }
                let start = Instant::now();
                dev.step(&rows, 1, Output::Greedy, false)?;
                decode_us.push(start.elapsed().as_secs_f64() * 1e6);
                if profile && trial == 0 && pos == 1111 {
                    ensure!(unsafe { cudaProfilerStop() } == 0);
                }
                ensure!(dev.picks.len() >= batch);
                picks.extend_from_slice(&dev.picks[..batch]);
            }
            let row = serde_json::json!({
                "m": batch, "trial": trial, "prefill_us": prefill_us,
                "us": decode_us, "top1": picks
            });
            println!("{row}");
            for slot in 0..batch {
                dev.clear(slot)?;
            }
        }
    }
    Ok(())
}
