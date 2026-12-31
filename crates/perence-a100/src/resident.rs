use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn resident(data: &[u8]) -> bool {
    let Ok(page) = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }) else {
        return false;
    };
    if page == 0 || data.is_empty() || !(data.as_ptr() as usize).is_multiple_of(page) {
        return false;
    }
    let mut pages = vec![0; data.len().div_ceil(page)];
    let rc = unsafe {
        libc::mincore(
            data.as_ptr().cast_mut().cast(),
            data.len(),
            pages.as_mut_ptr(),
        )
    };
    rc == 0 && pages.iter().all(|p| p & 1 == 1)
}

pub(crate) fn lock_table(data: &[u8]) -> anyhow::Result<()> {
    // SAFETY: data is a live read-only file mapping throughout mlock.
    if unsafe { libc::mlock(data.as_ptr().cast(), data.len()) } != 0 {
        let err = std::io::Error::last_os_error();
        anyhow::bail!(
            "PERENCE_LOCK_PLE could not lock {} bytes: {err}. Check the memlock limit or disable the option",
            data.len()
        );
    }
    Ok(())
}

pub(crate) fn overlap<T>(data: &[u8], warm: bool, upload: impl FnOnce() -> T) -> T {
    overlap_many(&[data], warm, upload)
}

pub(crate) fn overlap_many<T>(maps: &[&[u8]], warm: bool, upload: impl FnOnce() -> T) -> T {
    const SPAN: usize = 32 << 20;
    let Ok(page) = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }) else {
        return upload();
    };
    if !page.is_power_of_two() || page > SPAN {
        return upload();
    }
    let mut blocks = Vec::new();
    for data in maps {
        let skip = data.as_ptr().align_offset(page).min(data.len());
        if warm && skip != 0 {
            std::hint::black_box(data[0]);
        }
        blocks.extend(data[skip..].chunks(SPAN));
    }
    let workers = thread::available_parallelism()
        .map_or(0, |n| n.get().saturating_sub(14))
        .clamp(usize::from(warm), if warm { 4 } else { 10 })
        .min(blocks.len());
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        for lane in 0..workers {
            let done = &done;
            let blocks = &blocks;
            let prepare = move || {
                for &block in blocks.iter().skip(lane).step_by(workers) {
                    if !warm && done.load(Ordering::Relaxed) {
                        break;
                    }
                    if warm || resident(block) {
                        std::hint::black_box(block.chunks(page).fold(0u8, |a, p| a ^ p[0]));
                    }
                }
            };
            if thread::Builder::new().spawn_scoped(scope, prepare).is_err() {
                if warm {
                    prepare();
                } else {
                    break;
                }
            }
        }
        let result = upload();
        done.store(true, Ordering::Relaxed);
        result
    })
}

#[cfg(test)]
mod tests {
    use memmap2::MmapMut;

    #[test]
    fn only_whole_resident_spans_can_be_prepared() {
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let mut memory = MmapMut::map_anon(page * 6).unwrap();
        memory[page] = 71;
        memory[page * 2] = 9;
        let memory = memory.make_read_only().unwrap();
        assert!(!super::resident(&memory[..]));
        assert!(super::resident(&memory[page..2 * page + 1]));
        assert!(super::resident(&memory[page..3 * page]));
        assert!(!super::resident(&memory[page..3 * page + 1]));
        assert!(!super::resident(&memory[page + 1..2 * page]));
        assert!(!super::resident(&[]));
        assert_eq!((memory[page], memory[2 * page]), (71, 9));
    }

    #[test]
    fn loader_returns_the_original_error_once_and_joins_the_workers() {
        let mut memory = MmapMut::map_anon(5 << 20).unwrap();
        memory.fill(42);
        let memory = memory.make_read_only().unwrap();
        let mut calls = 0;
        let result = super::overlap(&memory[4096..], false, || {
            calls += 1;
            Result::<(), _>::Err("upload")
        });
        assert_eq!(result, Err("upload"));
        assert_eq!(calls, 1);
        assert!(memory.iter().all(|&b| b == 42));
    }

    #[test]
    fn locking_reports_a_restricted_host_or_populates_the_read_only_mapping() {
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let memory = MmapMut::map_anon(page * 2)
            .unwrap()
            .make_read_only()
            .unwrap();
        match super::lock_table(&memory[1..]) {
            Ok(()) => assert!(super::resident(&memory)),
            Err(e) => {
                let message = e.to_string();
                assert!(message.contains("PERENCE_LOCK_PLE"));
                assert!(message.contains(&(page * 2 - 1).to_string()));
            }
        }
    }

    #[test]
    fn warm_split_tables_visit_unaligned_heads_and_tails() {
        let a = MmapMut::map_anon(8193).unwrap().make_read_only().unwrap();
        let b = MmapMut::map_anon(12289).unwrap().make_read_only().unwrap();
        let result = super::overlap_many(&[&a[11..], &b[17..]], true, || 42);
        assert_eq!(result, 42);
        assert!(super::resident(&a));
        assert!(super::resident(&b));
    }

    #[test]
    fn requested_read_ahead_visits_nonresident_spans_after_fast_upload() {
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let memory = MmapMut::map_anon((33 << 20) + 3 * page)
            .unwrap()
            .make_read_only()
            .unwrap();
        assert!(!super::resident(&memory));
        assert_eq!(super::overlap(&memory[1..], true, || 37), 37);
        assert!(super::resident(&memory[page..]));
    }
}

#[cfg(test)]
#[test]
fn random_ple_advice_preserves_unaligned_cross_page_rows() {
    use memmap2::MmapOptions;
    use std::os::unix::fs::FileExt;
    let path = std::env::temp_dir().join(format!("perence-faults-{}", std::process::id()));
    let file = std::fs::File::options().read(true).write(true).create_new(true).open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize };
    file.set_len((page * 3) as u64).unwrap();
    file.write_all_at(&[7; 128], (page - 9) as u64).unwrap();
    let map = unsafe { MmapOptions::new().offset((page - 9) as u64).len(page).map(&file).unwrap() };
    assert!(cold_ple(std::slice::from_ref(&map)));
    assert!(random_ple(std::slice::from_ref(&map)));
    hint_ple(&map, 0);
    hint_ple(&map, page - 128);
    assert_eq!(map[..128], [7; 128]);
    assert_eq!(map[page-128..], [0;128]);
}

// PLE addresses are hashes, so streaming read-ahead brings in mostly unrelated
// pages. Restrict this advice to the individual lazy file mappings.
pub(crate) fn random_ple(maps: &[memmap2::Mmap]) -> bool {
    let mut ok = true;
    for map in maps {
        ok &= map.advise(memmap2::Advice::Random).is_ok();
    }
    ok
}

pub(crate) fn cold_ple(maps: &[memmap2::Mmap]) -> bool {
    // Use a sample of interior pages as a performance hint only. Do not fault
    // the table into RAM. The data is always read through the same mapping.
    let Ok(page) = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }) else {
        return true;
    };
    if !page.is_power_of_two() {
        return true;
    }
    maps.iter().any(|map| {
        let middle = &map[map.len()/2..];
        let skip = middle.as_ptr().align_offset(page);
        !middle.get(skip..).and_then(|s| s.get(..page)).is_some_and(resident)
    })
}

pub(crate) fn hint_ple(map: &memmap2::Mmap, pos: usize) {
    // memmap2 accounts for unaligned shard headers. A 128-byte row can
    // straddle two pages. On any advice failure the normal fault path works.
    let _ = map.advise_range(memmap2::Advice::WillNeed, pos, 128);
}

// Track submitted hints, not page residency. A false return never skips a
// table read. Expire the history so a reclaimed page can be prefetched again.
pub(crate) struct PleHints {
    shift: u32,
    bases: Vec<usize>,
    seen: Box<[AtomicU64]>,
    started: Instant,
}

impl PleHints {
    pub(crate) fn new(maps: &[memmap2::Mmap]) -> Option<Self> {
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
        if page < 128 || !page.is_power_of_two() {
            return None;
        }
        let ranges = maps.iter().map(|map| (map.as_ptr() as usize % page, map.len()));
        Some(Self::with_layout(page, ranges))
    }

    fn with_layout(page: usize, ranges: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let mut pages = 0;
        let bases = ranges.into_iter().map(|(offset, len)| {
            let base = pages * page + offset;
            pages += (offset + len).div_ceil(page);
            base
        }).collect();
        Self {
            shift: page.trailing_zeros(),
            bases,
            seen: (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            started: Instant::now(),
        }
    }

    pub(crate) fn refresh(&mut self, now: Instant) {
        if now.duration_since(self.started) >= Duration::from_secs(60) {
            for word in &mut self.seen {
                *word.get_mut() = 0;
            }
            self.started = now;
        }
    }

    #[inline]
    fn mark(&self, page: usize) -> bool {
        let word = &self.seen[page / 64];
        let mask = 1u64 << (page % 64);
        // The read-only path avoids bouncing a hot word between workers.
        word.load(Ordering::Relaxed) & mask == 0
            && word.fetch_or(mask, Ordering::Relaxed) & mask == 0
    }

    #[inline]
    pub(crate) fn claim(&self, segment: usize, offset: usize) -> bool {
        let start = self.bases[segment] + offset;
        let first = start >> self.shift;
        let last = (start + 127) >> self.shift;
        let new = self.mark(first);
        if last != first {
            return self.mark(last) || new;
        }
        new
    }
}

#[cfg(test)]
mod hint_tests {
    use super::PleHints;
    use std::time::{Duration, Instant};

    #[test]
    fn hints_cover_unaligned_rows_and_separate_maps() {
        let mut hints = PleHints::with_layout(4096, [(4088, 8192), (0, 4096)]);
        // A row at offset 128 is wholly on page 1. The row before it
        // straddles pages 0 and 1 and still needs page 0.
        assert!(hints.claim(0, 128));
        assert!(hints.claim(0, 0));
        assert!(!hints.claim(0, 0));
        assert!(!hints.claim(0, 4096 - 128));
        assert!(hints.claim(0, 4096));
        assert!(!hints.claim(0, 8192 - 128));
        assert!(hints.claim(1, 0));
        assert!(!hints.claim(1, 4096 - 128));
        hints.refresh(Instant::now() + Duration::from_secs(61));
        assert!(hints.claim(0, 0));
        assert!(hints.claim(1, 0));
    }

    #[test]
    fn parallel_tiles_submit_one_hint_per_page() {
        let hints = PleHints::with_layout(4096, [(0, 4096 * 129)]);
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..8)
                .map(|lane| {
                    let hints = &hints;
                    s.spawn(move || {
                        (0..129).filter(|i| hints.claim(0, i * 4096 + lane * 128)).count()
                    })
                })
                .collect();
            assert_eq!(handles.into_iter().map(|h| h.join().unwrap()).sum::<usize>(), 129);
        });
    }
}
