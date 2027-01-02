//! Issue best-effort page advice for a bounded part of the next prompt
//! batch. Only the read-only mappings, page tracker and table indices
//! cross threads. Neither token histories nor output buffers are shared.
use super::{Ngrams, PleHints, Row, ple_workers::PleWorkers};
use memmap2::Mmap;
use std::sync::{Arc, mpsc};

const MAX_ROWS: usize = 2048;

#[derive(Default)]
pub(crate) struct Ahead {
    ids: Vec<usize>,
    running: Option<mpsc::Receiver<()>>,
}

impl Ahead {
    pub(crate) fn select(cold: bool, size: usize, flag: Option<&str>) -> Option<Self> {
        (cold && size >= 3 && flag.is_none_or(|s| s == "1")).then(Self::default)
    }

    pub(crate) fn available(&mut self) -> bool {
        if let Some(rx) = &self.running {
            if let Err(mpsc::TryRecvError::Empty) = rx.try_recv() {
                return false;
            }
            self.running = None;
        }
        true
    }

    pub(crate) fn stage<'a>(
        &mut self,
        ngrams: &Ngrams,
        prompts: impl IntoIterator<Item = &'a [i32]>,
    ) {
        self.ids.clear();
        if !self.available() {
            return;
        }
        for tokens in prompts {
            for i in 0..tokens.len() {
                if self.ids.len() == MAX_ROWS * 16 {
                    return;
                }
                let Ok(row) = Row::from_history(0, tokens, i) else {
                    self.ids.clear();
                    return;
                };
                let mut ids = [0; 16];
                ngrams.indices(&row, &mut ids);
                self.ids.extend_from_slice(&ids);
            }
        }
    }

    fn spawn(&mut self, workers: &PleWorkers, job: impl FnOnce() + Send + 'static) -> bool {
        let PleWorkers::Team(pool) = workers else {
            return false;
        };
        if pool.current_num_threads() < 2 || !self.available() {
            return false;
        }
        let (done, rx) = mpsc::channel();
        self.running = Some(rx);
        pool.spawn(move || {
            job();
            // Closing the channel signals that the closure and its
            // mapping references have been consumed, even during teardown.
            drop(done);
        });
        true
    }

    // Only the anchor is known before the draft pass. Keep any staged
    // prompt IDs for later, after this step's demand reads have finished.
    pub(crate) fn anchors(
        &mut self,
        workers: &PleWorkers,
        maps: &Arc<[Mmap]>,
        hints: &Arc<PleHints>,
        ngrams: &Ngrams,
        anchors: &[Row],
    ) -> bool {
        if !(24..=64).contains(&anchors.len()) || !self.available() {
            return false;
        }
        let mut ids = Vec::with_capacity(16 * anchors.len());
        for row in anchors {
            let mut group = [0; 16];
            ngrams.indices(row, &mut group);
            ids.extend_from_slice(&group);
        }
        self.advise(workers, maps, hints, ids)
    }

    pub(crate) fn issue(
        &mut self,
        workers: &PleWorkers,
        maps: &Arc<[Mmap]>,
        hints: &Arc<PleHints>,
    ) -> bool {
        if self.ids.is_empty() {
            return false;
        }
        let ids = std::mem::take(&mut self.ids);
        self.advise(workers, maps, hints, ids)
    }

    fn advise(
        &mut self,
        workers: &PleWorkers,
        maps: &Arc<[Mmap]>,
        hints: &Arc<PleHints>,
        ids: Vec<usize>,
    ) -> bool {
        let maps = Arc::clone(maps);
        let hints = Arc::clone(hints);
        self.spawn(workers, move || {
            let stride = maps[0].len();
            for index in ids {
                let start = index * 128;
                let (segment, pos) = (start / stride, start % stride);
                if hints.claim(segment, pos) {
                    crate::resident::hint_ple(&maps[segment], pos);
                }
            }
        })
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        if let Some(rx) = self.running.take() {
            let _ = rx.recv();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Ahead, MAX_ROWS};
    use crate::cache::{Ngrams, PleHints, Row, ple_workers::PleWorkers};
    use std::sync::{Arc, mpsc};

    #[test]
    fn only_cold_workers_with_capacity_can_prefetch() {
        for size in 0..=8 {
            for flag in [None, Some("1")] {
                assert!(Ahead::select(false, size, flag).is_none());
                assert_eq!(Ahead::select(true, size, flag).is_some(), size >= 3);
            }
            for flag in ["0", "", "no"] {
                assert!(Ahead::select(true, size, Some(flag)).is_none());
            }
        }
    }

    #[test]
    fn no_queue_or_duplicate_job_and_drop_waits_for_borrower() {
        let workers = PleWorkers::new(4);
        let mut ahead = Ahead::default();
        assert!(ahead.available());
        let (tx, rx) = mpsc::channel();
        let (done, wait) = mpsc::channel();
        ahead.spawn(&workers, move || {
            rx.recv().unwrap();
            done.send(42).unwrap();
        });
        assert!(!ahead.available());
        assert!(!ahead.spawn(&workers, || panic!("queued another job")));
        tx.send(()).unwrap();
        drop(ahead);
        assert_eq!(wait.try_recv().unwrap(), 42);
        let mut ahead = Ahead::default();
        for count in [0, 1, 2] {
            assert!(!ahead.spawn(&PleWorkers::new(count), || panic!("small pool")));
            assert!(ahead.available());
        }
    }

    #[test]
    fn advise_only_current_anchors_without_displacing_a_prompt() {
        let g = Ngrams {
            factors: [17771, -111, 141],
            sizes: [257; 16],
            offsets: std::array::from_fn(|i| i as i64 * 257),
        };
        let maps: Arc<[memmap2::Mmap]> = (0..2)
            .map(|_| {
                memmap2::MmapMut::map_anon(8 * 257 * 128)
                    .unwrap()
                    .make_read_only()
                    .unwrap()
            })
            .collect();
        let pool = PleWorkers::new(4);
        let rows: Vec<_> = (0..65)
            .map(|i| Row::from_history(i, &[i as i32 + 2, 33, 41], 2).unwrap())
            .collect();
        for n in [0, 1, 23, 24, 32, 64, 65] {
            let h = Arc::new(PleHints::new(&maps).unwrap());
            let mut a = Ahead::default();
            a.stage(&g, [&[17, 52][..]]);
            let expected = a.ids.clone();
            let enabled = (24..=64).contains(&n);
            assert_eq!(a.anchors(&pool, &maps, &h, &g, &rows[..n]), enabled);
            assert_eq!(a.ids, expected);
            drop(a);
            let mut ids = [0; 16];
            let mut fresh = 0;
            for r in &rows[..n] {
                g.indices(r, &mut ids);
                for id in ids {
                    let start = id * 128;
                    fresh += h.claim(start / maps[0].len(), start % maps[0].len()) as usize;
                }
            }
            assert_eq!(fresh == 0, enabled || n == 0);
        }
    }

    #[test]
    fn limited_ids_keep_each_prompt_history_local_and_never_change_data() {
        let n = Ngrams {
            factors: [-219, 87911, i64::MAX],
            sizes: [1021; 16],
            offsets: std::array::from_fn(|i| i as i64 * 1021),
        };
        let mut inputs = vec![vec![1, 2, 3], vec![222, 333]];
        let mut ahead = Ahead::default();
        ahead.stage(&n, inputs.iter().map(Vec::as_slice));
        let mut want = Vec::new();
        for tokens in &inputs {
            for i in 0..tokens.len() {
                let mut ids = [0; 16];
                n.indices(&Row::from_history(0, tokens, i).unwrap(), &mut ids);
                want.extend(ids);
            }
        }
        assert_eq!(ahead.ids, want);
        ahead.stage(&n, [vec![1, -1, 3].as_slice()]);
        assert!(ahead.ids.is_empty());
        inputs.push(vec![1; 8192]);
        ahead.stage(&n, inputs.iter().map(Vec::as_slice));
        assert_eq!(ahead.ids.len(), MAX_ROWS * 16);
        let maps: Arc<[memmap2::Mmap]> = (0..2)
            .map(|_| {
                let mut m = memmap2::MmapMut::map_anon(1021 * 8 * 128).unwrap();
                m[0] = 77;
                m.make_read_only().unwrap()
            })
            .collect();
        let mut hints = Arc::new(PleHints::new(&maps).unwrap());
        let workers = PleWorkers::new(4);
        assert!(ahead.issue(&workers, &maps, &hints));
        assert!(ahead.ids.is_empty());
        drop(ahead);
        assert!(Arc::get_mut(&mut hints).is_some());
        assert_eq!(Arc::strong_count(&maps), 1);
        for address in want {
            let offset = address * 128;
            assert!(!hints.claim(offset / maps[0].len(), offset % maps[0].len()));
        }
        assert!(maps.iter().all(|m| m[0] == 77));
    }
}
