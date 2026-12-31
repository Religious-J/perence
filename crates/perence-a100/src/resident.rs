use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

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
