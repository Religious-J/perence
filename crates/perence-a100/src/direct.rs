//! Plan lossless reads into the same device offsets as PRCH8O01.
//! The checkpoint must remain immutable while any PLE mappings are live.
use super::*;
use std::os::fd::AsRawFd;

#[repr(C)]
pub(crate) struct Transfer {
    src: usize,
    dst: usize,
    len: usize,
    fd: i32,
    scale: i32,
}

pub(crate) struct Plan {
    index: SafetensorsIndex,
    // Keep borrowed file descriptors valid until all upload lanes join.
    draft: Option<SafetensorsIndex>,
    tensors: Tensors,
    jobs: Vec<Transfer>,
    pub(crate) tables: Vec<Mmap>,
    owned: bool,
    stamp: [u8; 32],
}

pub(crate) enum Input {
    Packed(Image),
    Direct(Box<Plan>),
}

// Only PLE stays mapped after the native loader joins. No open descriptors,
// tensor index, host buffers or transfer lists are needed at inference time.
pub(crate) enum Host {
    Packed(Image),
    Split(std::sync::Arc<[Mmap]>),
}

impl Plan {
    fn open(root: &Path, draft_dir: Option<&Path>) -> Result<Self> {
        let start = Instant::now();
        if let Some(dir) = draft_dir {
            check_draft_config(dir)?;
        }
        let stamp = source_stamp(root, draft_dir)?;
        let index = official_source(root)?;
        let (mut tensors, size) = layout()?;
        let table = &tensors[PLE_TABLE];
        let mut jobs = Vec::new();
        let mut bytes = 0;
        for job in extents(&index, &tensors)? {
            let Some(dst) = job.device_offset(table.offset, size)? else {
                continue;
            };
            let file = index.shard_file(job.shard).context("missing shard file")?;
            jobs.push(Transfer {
                src: job.src,
                dst,
                len: job.len,
                fd: file.as_raw_fd(),
                scale: i32::from(job.check == Kind::F32),
            });
            bytes += job.len;
        }
        // layout and extents validate destination order, shape, dtype and coverage.
        ensure!(
            !jobs.is_empty()
                && bytes + table.bytes == tensors.values().map(|t| t.bytes).sum::<usize>(),
            "incomplete device weights"
        );
        let mut tables = Vec::with_capacity(PLE_SPLIT_NGRAM_PARTS);
        let mut owned = true;
        for i in 0..PLE_SPLIT_NGRAM_PARTS {
            let name = format!("{SHARD_PREFIX}{i}.weight");
            let m = index.tensor_meta(&name).context("missing PLE shard")?;
            let file = index
                .shard_file(m.shard_index)
                .context("missing PLE file")?;
            owned &= file.metadata()?.uid() == unsafe { libc::geteuid() };
            // The tensor data is generally not page aligned. memmap2 handles the
            // leading partial page. Do not populate or copy the PLE data here.
            let map = unsafe {
                memmap2::MmapOptions::new()
                    .offset(m.file_offset as u64)
                    .len(m.byte_len)
                    .map(file)?
            };
            tables.push(map);
        }
        eprintln!(
            "loader=safetensors plan_s={:.6} shards={} transfers={} gpu_payload_bytes={bytes} ple_maps={} ple_bytes={}",
            start.elapsed().as_secs_f64(),
            index.shard_paths().len(),
            jobs.len(),
            tables.len(),
            table.bytes
        );
        let draft = draft_dir
            .map(|dir| append_draft(dir, &mut tensors, &mut jobs))
            .transpose()?;
        Ok(Self {
            index,
            draft,
            tensors,
            jobs,
            tables,
            owned,
            stamp,
        })
    }
}

impl Input {
    pub(crate) fn open(format: Format, path: &Path, draft: Option<&Path>) -> Result<Self> {
        if format == Format::Fp8 && path.is_dir() {
            Ok(Self::Direct(Box::new(Plan::open(path, draft)?)))
        } else {
            Ok(Self::Packed(format.open(path)?))
        }
    }

    pub(crate) fn tensors(&self) -> &Tensors {
        match self {
            Self::Packed(i) => i.tensors(),
            Self::Direct(p) => &p.tensors,
        }
    }

    pub(crate) fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors()
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }

    pub(crate) fn bytes(&self, name: &str) -> Result<&[u8]> {
        match self {
            Self::Packed(i) => i.bytes(name),
            Self::Direct(p) => {
                if let (Some(draft), Some(key)) = (&p.draft, name.strip_prefix("draft.")) {
                    Ok(draft.tensor_bytes(key)?)
                } else {
                    Ok(p.index.tensor_bytes(name)?)
                }
            }
        }
    }

    pub(crate) fn source(&self) -> (i32, usize, &[Transfer]) {
        match self {
            Self::Packed(i) => {
                let (file, offset) = i.source();
                (file.as_raw_fd(), offset, &[])
            }
            Self::Direct(p) => (-1, 0, &p.jobs),
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn owned(&self) -> bool {
        match self {
            Self::Packed(i) => i
                .source()
                .0
                .metadata()
                .is_ok_and(|m| m.uid() == unsafe { libc::geteuid() }),
            Self::Direct(p) => p.owned,
        }
    }

    pub(crate) fn finish(self) -> (Host, Option<[u8; 32]>) {
        match self {
            Self::Packed(i) => (Host::Packed(i), None),
            Self::Direct(p) => (Host::Split(p.tables.into()), Some(p.stamp)),
        }
    }
}

fn source_stamp(root: &Path, draft: Option<&Path>) -> Result<[u8; 32]> {
    let base = fingerprint(root)?;
    let Some(dir) = draft else { return Ok(base) };
    let mut digest = Sha256::new();
    digest.update(base);
    digest.update(Sha256::digest(fs::read(dir.join("config.json"))?));
    for word in stamp(&dir.join("model.safetensors"))? {
        digest.update(word.to_le_bytes());
    }
    Ok(digest.finalize().into())
}

fn check_draft_config(dir: &Path) -> Result<()> {
    let c: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
    let d = &c["dflash_config"];
    ensure!(
        c["architectures"][0] == "DFlash2DraftModel"
            && c["hidden_size"] == 2048
            && c["vocab_size"] == 248320
            && c["num_hidden_layers"] == 5
            && c["num_attention_heads"] == 16
            && c["num_key_value_heads"] == 2
            && c["head_dim"] == 128
            && c["sliding_window"] == 2048
            && c["rope_theta"] == 10000000
            && c["block_size"] == 8
            && d["target_layer_ids"] == serde_json::json!([19, 23, 27, 31, 35])
            && d["selector_top_k"] == 16
            && d["selector_rank"] == 256
            && d["mask_token_id"] == 248077,
        "unsupported DFlash2 config"
    );
    Ok(())
}

// Append the separate full-precision draft at the end of the device allocation.
// PLE is still host-only. Its virtual boundary moves, no target tensor does.
fn append_draft(
    dir: &Path,
    tensors: &mut Tensors,
    jobs: &mut Vec<Transfer>,
) -> Result<SafetensorsIndex> {
    let draft = check_index(
        dir,
        SafetensorsIndex::open_for_packing(dir, LoadFilter::all())?,
    )?;
    ensure!(
        draft.shard_paths() == [dir.join("model.safetensors")]
            && draft.tensor_names().count() == 81,
        "unexpected DFlash2 checkpoint"
    );
    let mut ple = tensors.remove(PLE_TABLE).context("missing PLE table")?;
    let mut cursor = ple.offset;
    let mut add = |key: &str, shape: &[usize]| -> Result<()> {
        let m = draft
            .tensor_meta(key)
            .with_context(|| format!("missing draft.{key}"))?;
        ensure!(
            m.dtype == DType::BF16 && m.shape == shape,
            "invalid draft.{key}"
        );
        let name = format!("draft.{key}");
        reserve(tensors, &mut cursor, &name, Kind::BF16, shape.to_vec())?;
        let t = &tensors[&name];
        ensure!(t.bytes == m.byte_len, "invalid size for {name}");
        jobs.push(Transfer {
            src: m.file_offset,
            dst: t.offset,
            len: t.bytes,
            fd: draft
                .shard_file(m.shard_index)
                .context("missing draft file")?
                .as_raw_fd(),
            scale: 0,
        });
        Ok(())
    };
    add("fc.weight", &[2048, 10240])?;
    add("hidden_norm.weight", &[2048])?;
    add("norm.weight", &[2048])?;
    add("candidate_selector.hidden_projection.weight", &[256, 2048])?;
    for k in ["predecessor", "successor"] {
        add(&format!("candidate_selector.{k}_codebook"), &[248320, 256])?;
    }
    for i in 0..5 {
        let mut put = |key: &str, shape: &[usize]| add(&format!("layers.{i}.{key}"), shape);
        put("input_layernorm.weight", &[2048])?;
        put("post_attention_layernorm.weight", &[2048])?;
        for kind in ["attention_conv", "mlp_conv"] {
            put(&format!("{kind}.base_kernel"), &[2, 2, 2048])?;
            put(&format!("{kind}.kernel_projection.weight"), &[512, 2048])?;
        }
        put("self_attn.q_norm.weight", &[128])?;
        put("self_attn.k_norm.weight", &[128])?;
        put("self_attn.q_proj.weight", &[2048, 2048])?;
        put("self_attn.k_proj.weight", &[256, 2048])?;
        put("self_attn.v_proj.weight", &[256, 2048])?;
        put("self_attn.o_proj.weight", &[2048, 2048])?;
        put("mlp.gate_proj.weight", &[6144, 2048])?;
        put("mlp.up_proj.weight", &[6144, 2048])?;
        put("mlp.down_proj.weight", &[2048, 6144])?;
    }
    ple.offset = cursor
        .checked_next_multiple_of(4096)
        .context("draft too large")?;
    eprintln!(
        "draft_model=dflash2 draft_tensors=81 draft_lm_head=bf16 draft_source={}",
        dir.display()
    );
    tensors.insert(PLE_TABLE.to_owned(), ple);
    Ok(draft)
}

pub(crate) fn check_snapshot(root: &Path, draft: Option<&Path>, stamp: [u8; 32]) -> Result<()> {
    ensure!(
        stamp == source_stamp(root, draft)?,
        "safetensors source changed during upload, retry"
    );
    Ok(())
}

#[cfg(test)]
mod draft_tests {
    use super::*;

    #[test]
    fn exact_official_target_plus_dflash() -> Result<()> {
        let (Some(model), Some(draft)) = (
            std::env::var_os("MODEL_FP8"),
            std::env::var_os("PERENCE_TEST_DFLASH"),
        ) else {
            return Ok(());
        };
        let model = Path::new(&model);
        let a = Plan::open(model, None)?;
        let b = Plan::open(model, Some(Path::new(&draft)))?;
        assert_eq!(b.tensors.len(), a.tensors.len() + 81);
        assert_eq!(b.jobs.len(), a.jobs.len() + 81);
        for (name, t) in &a.tensors {
            let u = &b.tensors[name];
            if name != PLE_TABLE {
                assert_eq!(u.offset, t.offset);
            }
            assert_eq!((u.kind, u.bytes, &u.shape), (t.kind, t.bytes, &t.shape));
        }
        for (x, y) in a.jobs.iter().zip(&b.jobs) {
            assert_eq!(
                (x.src, x.dst, x.len, x.scale),
                (y.src, y.dst, y.len, y.scale)
            );
        }
        let boundary = a.tensors[PLE_TABLE].offset;
        let mut end = boundary;
        for t in &b.jobs[a.jobs.len()..] {
            assert_eq!(t.dst, end);
            assert_eq!(t.scale, 0);
            assert!(t.fd >= 0);
            end += t.len;
        }
        assert_eq!(end - boundary, 790317568);
        assert_eq!(b.tensors[PLE_TABLE].offset, end.next_multiple_of(4096));
        for l in 0..5 {
            let key = |name: &str| &b.tensors[&format!("draft.layers.{l}.{name}.weight")];
            for (x, y) in [
                ("self_attn.q_proj", "self_attn.k_proj"),
                ("self_attn.k_proj", "self_attn.v_proj"),
                ("mlp.gate_proj", "mlp.up_proj"),
            ] {
                assert_eq!(key(x).offset + key(x).bytes, key(y).offset);
            }
        }
        assert_eq!(b.tensors["lm_head.weight"].kind, Kind::BF16);
        Ok(())
    }
}
