// Perence full forward pass at a fixed decode batch. No HTTP scheduling.
use anyhow::{Result, ensure};
use perence_a100::{
    cache::Row,
    device::{Device, Output},
    weights::Format,
};
use std::{env, fs, path::Path, time::Instant};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(args.len() == 4, "fixed IMAGE INPUT_JSON LABEL");
    let inputs: Vec<Vec<i32>> = serde_json::from_slice(&fs::read(&args[2])?)?;
    ensure!(inputs.len() == 32 && inputs.iter().all(|v| v.len() == 1024));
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
    for batch in [1, 8, 16, 32] {
        for trial in -1..repeats {
            let mut seqs = inputs[..batch].to_vec();
            for (slot, seq) in seqs.iter_mut().enumerate() {
                let rows = (0..seq.len())
                    .map(|p| Row::from_history(slot, seq, p))
                    .collect::<Result<Vec<_>>>()?;
                dev.step(&rows, rows.len(), Output::Greedy, false)?;
                seq.push(dev.picks[0]);
            }
            let mut rows = Vec::with_capacity(batch);
            let mut times = Vec::with_capacity(127);
            for pos in 1024..1151 {
                rows.clear();
                for (slot, seq) in seqs.iter().enumerate() {
                    rows.push(Row::from_history(slot, seq, pos)?);
                }
                let start = Instant::now();
                dev.step(&rows, 1, Output::Greedy, false)?;
                times.push(start.elapsed().as_secs_f64() * 1e6);
                ensure!(dev.picks.len() >= batch);
                for (slot, seq) in seqs.iter_mut().enumerate() {
                    seq.push(dev.picks[slot]);
                }
            }
            let generated: Vec<_> = seqs.iter().map(|v| &v[1024..]).collect();
            let row = serde_json::json!({
                "schedule": args[3], "m": batch, "trial": trial,
                "us": times, "output": generated
            });
            println!("{row}");
            for slot in 0..batch {
                dev.clear(slot)?;
            }
        }
    }
    Ok(())
}
