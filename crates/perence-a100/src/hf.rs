//! Qwen4-35B-A3B-FP8 indexed safetensors -> PRCH8O01. All copies are lossless.
use super::*;
use qwen4_server::qwen4_tokenizer::{
    EXPECTED_BASE_VOCAB_SIZE, EXPECTED_TOTAL_VOCAB_SIZE, NUM_RESERVED_SPECIAL_TOKENS,
    Qwen4Tokenizer,
};
use std::collections::HashMap;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::PathBuf;

#[cfg(test)]
#[path = "hf_tests.rs"]
mod tests;

// Match the existing offline image order, including the contiguous Q/K/V,
// GDN QKV/Z and shared Gate/Up matrices expected by the Hopper loader.
fn position(name: &str) -> (u8, usize, u8, &str) {
    if name == PLE_SCALE {
        return (0, 0, 1, name);
    }
    if let Some(s) = name.strip_prefix("model.visual.blocks.") {
        return (4, s.split('.').next().unwrap().parse().unwrap(), 0, name);
    }
    if let Some(s) = name.strip_prefix("model.language_model.layers.")
        && let Some((i, field)) = s.split_once('.')
        && !field.starts_with("ple.")
    {
        let n = i.parse().unwrap(); // Keys come only from the embedded manifest.
        if field.starts_with("linear_attn.") {
            return (2, n, 0, name);
        }
        if let Some(q) = field.strip_prefix("self_attn.") {
            let slot = match q {
                "q_proj.weight" => 0,
                "k_proj.weight" => 1,
                "v_proj.weight" => 2,
                _ => 3,
            };
            return (3, n, slot, name);
        }
        return (1, n, 0, name);
    }
    (0, 0, 0, name)
}

fn layout() -> Result<(Tensors, usize)> {
    let mut schema: Vec<_> = official_schema()?.into_iter().collect();
    schema.sort_unstable_by(|a, b| position(&a.0).cmp(&position(&b.0)));
    let mut dst = Tensors::new();
    let mut size = 0;
    for (name, (kind, shape)) in schema {
        reserve(&mut dst, &mut size, &name, kind, shape)?;
    }
    for i in 0..40 {
        for (proj, n, k) in [("gate_up_proj", 1024, 2048), ("down_proj", 2048, 512)] {
            let key = format!("model.language_model.layers.{i}.mlp.experts.{proj}");
            reserve(&mut dst, &mut size, &key, Kind::E4M3, vec![256, n, k])?;
            reserve(
                &mut dst,
                &mut size,
                &format!("{key}.scale"),
                Kind::F32,
                vec![256, n / 128, k / 128],
            )?;
        }
    }
    reserve(
        &mut dst,
        &mut size,
        PLE_TABLE,
        Kind::E4M3,
        vec![160003584, PLE_HEAD_DIM],
    )?;
    validate(Format::Fp8, &dst, size, Layout::Official)?;
    Ok((dst, size))
}

struct Extent {
    shard: usize,
    src: usize,
    dest: usize,
    len: usize,
    check: Kind,
}

fn extents(base: &SafetensorsIndex, tensors: &Tensors) -> Result<Vec<Extent>> {
    let mut jobs = Vec::new();
    let mut used = 0;
    for (key, t) in tensors {
        let mut end = t.offset;
        let mut append = |name: &str, shape: &[usize]| -> Result<()> {
            let m = base
                .tensor_meta(name)
                .with_context(|| format!("missing tensor {name}"))?;
            let dtype = match t.kind {
                Kind::BF16 => DType::BF16,
                Kind::E4M3 => DType::FP8E4M3,
                Kind::F32 => DType::F32,
                Kind::I64 => DType::I64,
                Kind::I8 => bail!("unexpected int8 tensor {name}"),
            };
            ensure!(
                m.dtype == dtype && m.shape == shape,
                "wrong dtype or shape for {name}"
            );
            for p in (0..m.byte_len).step_by(BLOCK) {
                jobs.push(Extent {
                    shard: m.shard_index,
                    src: m.file_offset + p,
                    dest: DATA_START + end + p,
                    len: BLOCK.min(m.byte_len - p),
                    check: if name == PLE_SCALE {
                        Kind::BF16
                    } else {
                        t.kind
                    },
                });
            }
            end += m.byte_len;
            used += 1;
            Ok(())
        };
        if key == PLE_TABLE {
            for i in 0..PLE_SPLIT_NGRAM_PARTS {
                append(
                    &format!("{SHARD_PREFIX}{i}.weight"),
                    &[t.shape[0] / PLE_SPLIT_NGRAM_PARTS, PLE_HEAD_DIM],
                )?;
            }
        } else if let Some((layer, proj)) = key.split_once(".mlp.experts.") {
            let (step, suffix) = if t.kind == Kind::F32 {
                (128, "_scale_inv")
            } else {
                (1, "")
            };
            let parts: &[&str] = if proj.starts_with("gate_up_proj") {
                &["gate_proj", "up_proj"]
            } else {
                &["down_proj"]
            };
            let shape = if parts.len() == 2 {
                [512 / step, 2048 / step]
            } else {
                [2048 / step, 512 / step]
            };
            for i in 0..256 {
                for p in parts {
                    append(
                        &format!("{layer}.mlp.experts.{i}.{p}.weight{suffix}"),
                        &shape,
                    )?;
                }
            }
        } else {
            append(key, &t.shape)?;
        }
        ensure!(end == t.offset + t.bytes, "incomplete tensor {key}");
    }
    ensure!(
        used == base
            .tensor_names()
            .filter(|k| !k.starts_with("mtp."))
            .count(),
        "unexpected tensors in Qwen4 FP8 checkpoint"
    );
    jobs.sort_unstable_by_key(|e| (e.shard, e.src));
    Ok(jobs)
}

#[cfg(any(feature = "native", test))]
impl Extent {
    fn device_offset(&self, boundary: usize, size: usize) -> Result<Option<usize>> {
        let start = self
            .dest
            .checked_sub(DATA_START)
            .context("extent in header")?;
        let end = start.checked_add(self.len).context("extent overflow")?;
        ensure!(self.len > 0 && end <= size, "extent outside layout");
        ensure!(
            start >= boundary || end <= boundary,
            "extent crosses PLE boundary"
        );
        Ok((start < boundary).then_some(start))
    }
}

#[cfg(feature = "native")]
#[path = "direct.rs"]
pub(crate) mod direct;

fn official_source(root: &Path) -> Result<SafetensorsIndex> {
    let config: serde_json::Value = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    let q = &config["quantization_config"];
    ensure!(
        config["model_type"] == "qwen4_moe"
            && q["quant_method"] == "fp8"
            && q["activation_scheme"] == "dynamic"
            && q["weight_block_size"] == serde_json::json!([128, 128]),
        "expected Qwen4-35B-A3B-FP8 with dynamic 128x128 scales"
    );
    check_index(
        root,
        SafetensorsIndex::open_for_packing(root, LoadFilter::all())?,
    )
}

fn pack_official(root: &Path, tmp: &Path) -> Result<()> {
    let base = official_source(root)?;
    let (tensors, size) = layout()?;
    let mut jobs = extents(&base, &tensors)?;
    let file = File::options()
        .create_new(true)
        .mode(0o600)
        .read(true)
        .write(true)
        .open(tmp)?;
    eprintln!(
        "h8 packing shards={} extents={} bytes={}",
        base.shard_paths().len(),
        jobs.len(),
        size + DATA_START
    );
    file.set_len((size + DATA_START) as u64)?;
    parallel(&mut jobs, |_, job| {
        let mut buf = vec![0u8; job.len];
        base.shard_file(job.shard)
            .context("missing shard file")?
            .read_exact_at(&mut buf, job.src as u64)?;
        if job.check == Kind::F32 {
            for chunk in buf.as_chunks::<4>().0 {
                let x = f32::from_le_bytes(*chunk);
                ensure!(x.is_finite() && x > 0., "invalid FP8 block scale");
            }
        } else if job.check == Kind::BF16 && job.len == 2 {
            let x = half::bf16::from_le_bytes([buf[0], buf[1]]).to_f32();
            ensure!(x > 0. && x <= f32::MAX / 448., "invalid PLE scale");
        }
        file.write_all_at(&buf, job.dest as u64)?;
        Ok(())
    })?;
    eprintln!("h8 computing payload digest");
    let mapping = unsafe { Mmap::map(&file)? };
    let digest = payload_digest(&mapping[DATA_START..])?;
    drop(mapping);
    let json = serde_json::to_vec(&Header { tensors, digest })?;
    ensure!(json.len() <= DATA_START - 48, "image metadata overflow");
    file.write_all_at(OFFICIAL_MAGIC, 0)?;
    file.write_all_at(&(json.len() as u64).to_le_bytes(), 8)?;
    file.write_all_at(&Sha256::digest(&json), 16)?;
    file.write_all_at(&json, 48)?;
    file.sync_all()?;
    Ok(())
}

fn stamp(path: &Path) -> Result<[u64; 7]> {
    let m = path
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?;
    ensure!(m.is_file(), "not a regular file: {}", path.display());
    Ok([
        m.dev(),
        m.ino(),
        m.len(),
        m.mtime() as u64,
        m.mtime_nsec() as u64,
        m.ctime() as u64,
        m.ctime_nsec() as u64,
    ])
}

// Avoid scanning 55 GiB on every startup. Follow HF snapshot symlinks.
fn fingerprint(root: &Path) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    hash.update(OFFICIAL_MAGIC);
    hash.update(include_bytes!("official_layout.json"));
    for name in ["config.json", "model.safetensors.index.json"] {
        let file = root.join(name);
        hash.update(Sha256::digest(
            fs::read(&file).with_context(|| format!("read {}", file.display()))?,
        ));
    }
    let mut shards = Vec::new();
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.extension().is_some_and(|s| s == "safetensors") {
            shards.push(path);
        }
    }
    ensure!(
        !shards.is_empty(),
        "no safetensors shards in {}",
        root.display()
    );
    shards.sort_unstable();
    for path in shards {
        hash.update(Sha256::digest(path.as_os_str().as_encoded_bytes()));
        for v in stamp(&path)? {
            hash.update(v.to_le_bytes());
        }
    }
    Ok(hash.finalize().into())
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Receipt {
    source: [u8; 32],
    image: [u64; 7],
}

fn remove_if_present(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

fn cached(
    source: &Path,
    directory: &Path,
    build: impl FnOnce(&Path) -> Result<()>,
    check: impl Fn(&Path) -> Result<()>,
) -> Result<PathBuf> {
    let start = Instant::now();
    let root = source.canonicalize()?;
    let id = format!(
        "qwen4-{:x}",
        Sha256::digest(root.as_os_str().as_encoded_bytes())
    );
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(directory)
        .with_context(|| format!("create H8 cache {}", directory.display()))?;
    let base = directory.join(id);
    let path = base.with_extension("h8");
    let receipt = base.with_extension("json");
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(base.with_extension("lock"))?;
    lock.lock()?;
    let tmp = base.with_extension("h8.partial");
    let pending = base.with_extension("json.partial");
    remove_if_present(&tmp)?;
    remove_if_present(&pending)?;
    let source = fingerprint(&root)?;
    if let Ok(bytes) = fs::read(&receipt)
        && let Ok(saved) = serde_json::from_slice::<Receipt>(&bytes)
        && saved.source == source
        && stamp(&path).is_ok_and(|m| m == saved.image)
        && check(&path).is_ok()
    {
        eprintln!(
            "h8_cache=hit elapsed_s={:.3} path={}",
            start.elapsed().as_secs_f64(),
            path.display()
        );
        return Ok(path);
    }
    eprintln!(
        "h8_cache=miss source={} path={}",
        root.display(),
        path.display()
    );
    let result = (|| -> Result<()> {
        build(&tmp)?;
        check(&tmp)?;
        ensure!(
            source == fingerprint(&root)?,
            "source changed during H8 packing, retry"
        );
        fs::rename(&tmp, &path)?;
        let data = serde_json::to_vec(&Receipt {
            source,
            image: stamp(&path)?,
        })?;
        let f = File::options()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&pending)?;
        f.write_all_at(&data, 0)?;
        f.sync_all()?;
        fs::rename(&pending, &receipt)?;
        File::open(directory)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = remove_if_present(&tmp);
        let _ = remove_if_present(&pending);
    }
    result?;
    eprintln!(
        "h8_cache=built elapsed_s={:.3} path={}",
        start.elapsed().as_secs_f64(),
        path.display()
    );
    Ok(path)
}

pub fn resolve(root: &Path, cache_dir: Option<PathBuf>) -> Result<PathBuf> {
    if !root.is_dir() {
        ensure!(
            cache_dir.is_none(),
            "--h8-cache-dir requires an HF model directory"
        );
        return Ok(root.to_owned());
    }
    let env_path = |key| {
        std::env::var_os(key)
            .filter(|x| !x.is_empty())
            .map(PathBuf::from)
    };
    let cache = cache_dir
        .or_else(|| env_path("PERENCE_H8_CACHE_DIR"))
        .or_else(|| {
            env_path("XDG_CACHE_HOME")
                .or_else(|| env_path("HOME").map(|p| p.join(".cache")))
                .map(|p| p.join("perence/h8"))
        })
        .context("set PERENCE_H8_CACHE_DIR to a writable directory")?;
    cached(
        root,
        &cache,
        |p| pack_official(root, p),
        |p| {
            let img = Format::Fp8.open(p)?;
            ensure!(img.mapping.starts_with(OFFICIAL_MAGIC), "wrong H8 format");
            Ok(())
        },
    )
}

// Qwen4's tokenizer-compat stores mergeable byte ranks in the HF ByteLevel alphabet.
pub fn tokenizer(dir: &Path) -> Result<Qwen4Tokenizer> {
    if dir.join("tiktoken.model").is_file() {
        return Qwen4Tokenizer::from_dir(dir);
    }
    let raw = fs::read(dir.join("tokenizer.json")).with_context(|| {
        format!(
            "expected tokenizer.json or tiktoken.model in {}",
            dir.display()
        )
    })?;
    let json: serde_json::Value = serde_json::from_slice(&raw)?;
    ensure!(
        json["model"]["type"] == "BPE",
        "expected Qwen4 ByteLevel BPE"
    );
    let vocab = json["model"]["vocab"]
        .as_object()
        .context("missing BPE vocab")?;
    ensure!(
        vocab.len() == EXPECTED_BASE_VOCAB_SIZE,
        "wrong Qwen4 vocab size"
    );
    let mut inverse = HashMap::new();
    let mut escaped = 256;
    for byte in 0..=255u8 {
        let code = match byte {
            33..=126 | 161..=172 | 174..=255 => u32::from(byte),
            _ => {
                escaped += 1;
                escaped - 1
            }
        };
        inverse.insert(char::from_u32(code).unwrap(), byte);
    }
    let mut ranks = HashMap::with_capacity(vocab.len());
    let mut seen = vec![false; vocab.len()];
    for (word, id) in vocab {
        let i = id.as_u64().context("bad BPE id")? as usize;
        ensure!(
            i < seen.len() && !seen[i] && !word.is_empty(),
            "invalid BPE rank {i}"
        );
        seen[i] = true;
        let bytes = word
            .chars()
            .map(|c| inverse.get(&c).copied().context("invalid ByteLevel token"))
            .collect::<Result<Vec<_>>>()?;
        ranks.insert(bytes, i as i32);
    }
    let mut specials = HashMap::new();
    for token in json["added_tokens"]
        .as_array()
        .context("missing Qwen4 special tokens")?
    {
        let id = token["id"].as_u64().context("bad special token id")? as usize;
        ensure!(
            (EXPECTED_BASE_VOCAB_SIZE..EXPECTED_TOTAL_VOCAB_SIZE).contains(&id),
            "bad special token id {id}"
        );
        let s = token["content"].as_str().context("bad special token")?;
        ensure!(
            !s.is_empty() && specials.insert(id as i32, s.to_owned()).is_none(),
            "invalid special token {id}"
        );
    }
    let tok =
        Qwen4Tokenizer::from_in_memory_with_reserved(ranks, specials, NUM_RESERVED_SPECIAL_TOKENS)?;
    ensure!(
        tok.vocab_size() == EXPECTED_TOTAL_VOCAB_SIZE
            && tok.im_start_id() == Some(248045)
            && tok.im_end_id() == Some(248046)
            && tok.image_pad_id() == Some(248056),
        "incompatible Qwen4 tokenizer"
    );
    Ok(tok)
}
