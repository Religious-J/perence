use super::*;
use perence_a100::{policy::vision_positions, resize};
use qwen4_server::qwen4_tokenizer::{ENDOFTEXT_ID, IMAGE_PAD_ID};
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;

// Independently generated 192x192 monochrome checkerboard.
const PNG: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 192, 0, 0, 0, 192, 1,
    0, 0, 0, 0, 122, 167, 81, 170, 0, 0, 0, 44, 73, 68, 65, 84, 120, 218, 237, 203, 33, 1, 0, 0,
    8, 3, 176, 151, 164, 36, 41, 73, 112, 139, 218, 252, 50, 69, 182, 136, 97, 24, 134, 97, 24,
    134, 97, 24, 134, 97, 24, 134, 97, 188, 141, 3, 67, 5, 247, 121, 166, 251, 216, 131, 0, 0, 0,
    0, 73, 69, 78, 68, 174, 66, 96, 130,
];

fn record(out: &mut impl Write, dev: &Device, count: usize) -> Result<()> {
    assert_eq!(dev.logits.len(), count * VOCAB_SIZE);
    ensure!(dev.logits.iter().all(|x| x.is_finite()), "nonfinite score");
    let bytes: Vec<_> = dev.logits.iter().flat_map(|x| x.to_le_bytes()).collect();
    out.write_all(&bytes)?;
    Ok(())
}

#[test]
#[ignore = "writes a synthetic full-logit reference, compare two builds using cmp"]
fn snapshot() -> Result<()> {
    let file = PathBuf::from(std::env::var(CHECKPOINT.0)?).join(CHECKPOINT.1);
    let mut out = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(std::env::var("PERENCE_H20_SNAPSHOT")?)?,
    );
    let f = Format::Fp8;
    let mut dev = Device::open_for(&file, 5, 16384, 8192, true, true, (f, f.cache(Some("fp8"))?))?;
    let mut total = 0;
    for (n, image) in [
        (8, false),
        (9, false),
        (128, false),
        (1024, false),
        (2048, false),
        (2051, false),
        (2052, false),
        (2377, true),
        (2587, true),
        (4032, false),
        (4096, false),
        (8192, false),
    ] {
        let mut ids = vec![101, 307, ENDOFTEXT_ID, 4099];
        let mut grids = Vec::new();
        if image {
            let frame = resize::prepare(PNG)?;
            let (_, h, w) = frame.grid_thw;
            grids.push(frame.grid_thw);
            dev.encode_images(&[frame])?;
            ids.extend(std::iter::repeat_n(IMAGE_PAD_ID, h * w / 4));
        }
        ids.extend((ids.len()..n + 8).map(|i| ((i * 1417 + 197) % 99991) as i32));
        let mut rows = Vec::new();
        for (i, (rope, axes, vision)) in vision_positions(&ids, &grids)?.into_iter().enumerate() {
            let mut row = Row::from_history(0, &ids, i)?;
            row.rope = rope;
            row.axes = axes;
            row.vision = vision;
            rows.push(row);
        }
        dev.prefill(&rows[..n], Output::Logits, true, true, &|_| false)?;
        record(&mut out, &dev, 1)?;
        dev.replay(rows[n - 1], Output::Logits)?;
        record(&mut out, &dev, 1)?;
        dev.propose(&[rows[n]], 3, false, None)?;
        assert_eq!(dev.proposals.tokens.len(), 3);
        for token in &dev.proposals.tokens {
            out.write_all(&token.to_le_bytes())?;
        }
        dev.verify(&rows[n..n + 4], 4, Output::Logits)?;
        record(&mut out, &dev, 4)?;
        dev.commit(&[2])?;
        dev.step(&rows[n + 2..n + 3], 1, Output::Logits, true)?;
        record(&mut out, &dev, 1)?;
        total += 7;
        dev.clear(0)?;
        if [9, 1024, 4032].contains(&n) {
            // Exercise both skip-readout and save-hidden-without-readout.
            for save in [false, true] {
                dev.prefill(&rows[..n], Output::None, true, save, &|_| false)?;
                if save {
                    dev.replay(rows[n - 1], Output::Logits)?;
                    record(&mut out, &dev, 1)?;
                    total += 1;
                }
                dev.prefill(&rows[n..n + 8], Output::Logits, true, false, &|_| false)?;
                record(&mut out, &dev, 1)?;
                total += 1;
                dev.clear(0)?;
            }
        }
        if image {
            dev.clear_images()?;
        }
    }
    // Same 2304-row graph geometry, but only the fresh prompts may use the
    // dense prefix. A stale dispatch would ignore top groups for the suffix.
    for (i, start) in [0, 128, 0, 128, 0, 128, 0, 128].into_iter().enumerate() {
        let ids: Vec<_> = (0..start + 2304)
            .map(|j| ((i * 137 + j * 47 + 193) % 87001) as i32)
            .collect();
        let rows = (0..ids.len())
            .map(|pos| Row::from_history(0, &ids, pos))
            .collect::<Result<Vec<_>>>()?;
        if start > 0 {
            dev.step(&rows[..start], start, Output::None, false)?;
        }
        dev.step(&rows[start..], 2304, Output::Logits, false)?;
        record(&mut out, &dev, 1)?;
        total += 1;
        dev.clear(0)?;
    }
    assert_eq!(total, 101);
    out.flush()?;
    eprintln!("wrote {} finite logits and 36 draft IDs", total * VOCAB_SIZE);
    Ok(())
}
