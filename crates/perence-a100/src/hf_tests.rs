use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Temp(std::path::PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn fixture(test: &str) -> Result<Temp> {
    let root = std::env::temp_dir().join(format!("perence-hf-{}-{test}", std::process::id()));
    fs::create_dir(&root)?;
    fs::write(root.join("config.json"), "{}")?;
    fs::write(root.join("model.safetensors.index.json"), "{}")?;
    fs::write(root.join("a.safetensors"), "source")?;
    Ok(Temp(root))
}

fn good(path: &Path) -> Result<()> {
    ensure!(fs::read(path)? == b"valid");
    Ok(())
}

#[test]
fn concurrent_first_open_then_refresh_and_repair() -> Result<()> {
    let root = fixture("race")?;
    let cache = root.0.join("cache");
    let count = AtomicUsize::new(0);
    let open = || {
        cached(
            &root.0,
            &cache,
            |tmp| {
                count.fetch_add(1, Ordering::SeqCst);
                thread::sleep(std::time::Duration::from_millis(10));
                fs::write(tmp, b"valid")?;
                Ok(())
            },
            good,
        )
    };
    thread::scope(|s| {
        for _ in 0..6 {
            s.spawn(|| open().unwrap());
        }
    });
    let image = open()?;
    assert_eq!(count.load(Ordering::SeqCst), 1);
    fs::write(&image, "wrong")?;
    good(&open()?)?;
    assert_eq!(count.load(Ordering::SeqCst), 2);
    fs::write(root.0.join("a.safetensors"), "update")?;
    good(&open()?)?;
    assert_eq!(count.load(Ordering::SeqCst), 3);
    fs::write(root.0.join("config.json"), "{ }")?;
    good(&open()?)?;
    fs::write(root.0.join("model.safetensors.index.json"), "{ }")?;
    good(&open()?)?;
    assert_eq!(count.load(Ordering::SeqCst), 5);
    fs::remove_file(root.0.join("a.safetensors"))?;
    assert!(open().is_err());
    Ok(())
}

#[test]
fn interrupted_build_and_changing_shards_never_publish() -> Result<()> {
    let root = fixture("abort")?;
    let cache = root.0.join("cache");
    let build = |tmp: &Path| -> Result<()> {
        fs::write(tmp, "partial")?;
        bail!("interrupted")
    };
    assert!(cached(&root.0, &cache, build, good).is_err());
    let changed = |tmp: &Path| -> Result<()> {
        fs::write(tmp, "valid")?;
        fs::write(root.0.join("a.safetensors"), "new bytes")?;
        Ok(())
    };
    assert!(cached(&root.0, &cache, changed, good).is_err());
    for entry in fs::read_dir(cache)? {
        assert_eq!(entry?.path().extension().unwrap(), "lock");
    }
    Ok(())
}

#[test]
fn official_payload_layout() -> Result<()> {
    let (t, size) = layout()?;
    assert_eq!(size + DATA_START, 59_246_538_752);
    assert_eq!(t[PLE_TABLE].offset, 38_763_982_848);
    validate(Format::Fp8, &t, size, Layout::Official)?;
    let q = "model.language_model.layers.3.self_attn.";
    let m = |k: &str| &t[&format!("{q}{k}_proj.weight")];
    for (a, b) in [("q", "k"), ("k", "v")] {
        assert_eq!(m(a).offset + m(a).bytes, m(b).offset);
    }
    Ok(())
}

#[test]
fn tokenizer_matches_tiktoken_when_inputs_available() -> Result<()> {
    let (Some(hf), Some(model)) = (std::env::var_os("Q"), std::env::var_os("MODEL")) else {
        return Ok(());
    };
    let a = tokenizer(Path::new(&hf))?;
    let b = tokenizer(Path::new(&model))?;
    assert_eq!(a.special_tokens(), b.special_tokens());
    for id in 0..248_320 {
        assert_eq!(
            a.decode_single_token_bytes(id),
            b.decode_single_token_bytes(id)
        );
    }
    for msg in [
        "你好，四视图。",
        "<|im_start|>user\nHi! 🦊\n<|im_end|>",
        "x\n   🐈 42",
    ] {
        assert_eq!(a.tokenize_segment(msg, true), b.tokenize_segment(msg, true));
    }
    Ok(())
}

#[test]
fn direct_ranges_skip_the_header_and_ple_only() -> Result<()> {
    let range = |pos, len| {
        Extent {
            shard: 0,
            src: 123,
            dest: pos,
            len,
            check: Kind::F32,
        }
        .device_offset(4096, 8192)
    };
    assert_eq!(range(DATA_START, 16)?, Some(0));
    assert_eq!(range(DATA_START + 4080, 16)?, Some(4080));
    assert_eq!(range(DATA_START + 4096, 16)?, None);
    assert!(range(DATA_START - 1, 16).is_err());
    assert!(range(DATA_START + 4095, 16).is_err());
    assert!(range(DATA_START + 8192, 16).is_err());
    assert!(range(DATA_START, usize::MAX).is_err());
    Ok(())
}
