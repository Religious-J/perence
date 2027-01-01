//! Compare prefill and forced decode log probabilities with a reference JSONL.
use anyhow::{Result, ensure};
use perence_a100::{
    cache::Row,
    device::{Device, Output},
    weights::Format,
};
use serde_json::{Value, json};
use std::{io::BufRead, path::Path};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() == 2,
        "usage: official-check IMAGE < reference.jsonl"
    );
    let format = Format::Fp8;
    let mut dev = Device::open_for(
        Path::new(&args[1]),
        2,
        16384,
        4096,
        true,
        false,
        (format, format.cache(Some("bf16"))?),
    )?;
    for line in std::io::stdin().lock().lines() {
        let item: Value = serde_json::from_str(&line?)?;
        let mut ids: Vec<i32> = serde_json::from_value(item["prompt"].clone())?;
        let target: Vec<i32> = serde_json::from_value(item["output"].clone())?;
        let n = ids.len();
        ensure!((1..=dev.chunk).contains(&n));
        for (step, &token) in target.iter().enumerate() {
            let start = if step == 0 { 0 } else { ids.len() - 1 };
            let rows = (start..ids.len())
                .map(|i| Row::from_history(0, &ids, i))
                .collect::<Result<Vec<_>>>()?;
            dev.step(&rows, rows.len(), Output::Logits, false)?;
            let scores = &dev.logits;
            ensure!(scores.len() == 248320 && scores.iter().all(|x| x.is_finite()));
            let mut order: Vec<_> = (0..scores.len()).collect();
            let cmp = |a: &usize, b: &usize| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b));
            order.select_nth_unstable_by(10, cmp);
            order[..10].sort_unstable_by(cmp);
            let peak = f64::from(scores[order[0]]);
            let sum = scores
                .iter()
                .map(|&s| (f64::from(s) - peak).exp())
                .sum::<f64>();
            let logprob = f64::from(scores[usize::try_from(token)?]) - peak - sum.ln();
            println!(
                "{}",
                json!({"case":item["case"], "n":n, "step":step, "top":&order[..10],
                "target":token, "logprob":logprob, "max":peak})
            );
            ids.push(token);
        }
        dev.clear(0)?;
    }
    Ok(())
}
