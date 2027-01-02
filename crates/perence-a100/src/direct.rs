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
    Split(Vec<Mmap>),
}

impl Plan {
    fn open(root: &Path) -> Result<Self> {
        let start = Instant::now();
        let stamp = fingerprint(root)?;
        let index = official_source(root)?;
        let (tensors, size) = layout()?;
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
        ensure!(!jobs.is_empty() && bytes + table.bytes ==
                tensors.values().map(|t| t.bytes).sum::<usize>(), "incomplete device weights");
        let mut tables = Vec::with_capacity(PLE_SPLIT_NGRAM_PARTS);
        let mut owned = true;
        for i in 0..PLE_SPLIT_NGRAM_PARTS {
            let name = format!("{SHARD_PREFIX}{i}.weight");
            let m = index.tensor_meta(&name).context("missing PLE shard")?;
            let file = index.shard_file(m.shard_index).context("missing PLE file")?;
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
        eprintln!("loader=safetensors plan_s={:.6} shards={} transfers={} gpu_payload_bytes={bytes} ple_maps={} ple_bytes={}",
                  start.elapsed().as_secs_f64(), index.shard_paths().len(), jobs.len(),
                  tables.len(), table.bytes);
        Ok(Self { index, tensors, jobs, tables, owned, stamp })
    }
}

impl Input {
    pub(crate) fn open(format: Format, path: &Path) -> Result<Self> {
        if format == Format::Fp8 && path.is_dir() {
            Ok(Self::Direct(Box::new(Plan::open(path)?)))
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
        self.tensors().get(name).with_context(|| format!("missing tensor {name}"))
    }

    pub(crate) fn bytes(&self, name: &str) -> Result<&[u8]> {
        match self {
            Self::Packed(i) => i.bytes(name),
            Self::Direct(p) => Ok(p.index.tensor_bytes(name)?),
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
            Self::Packed(i) => i.source().0.metadata().is_ok_and(|m| m.uid() == unsafe { libc::geteuid() }),
            Self::Direct(p) => p.owned,
        }
    }

    pub(crate) fn finish(self) -> (Host, Option<[u8; 32]>) {
        match self {
            Self::Packed(i) => (Host::Packed(i), None),
            Self::Direct(p) => (Host::Split(p.tables), Some(p.stamp)),
        }
    }
}

pub(crate) fn check_snapshot(root: &Path, stamp: [u8; 32]) -> Result<()> {
    ensure!(stamp == fingerprint(root)?, "safetensors source changed during upload, retry");
    Ok(())
}
