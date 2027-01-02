//! Device-local workers for the split FP8 lexical table. A scoped borrow
//! keeps the pinned output and the mappings live until the last job returns.
use super::{NgramTable, Ngrams, Row, WORDS};
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) fn team_size(sms: i32, official: bool, requested: Option<&str>) -> usize {
    if !official || sms != 78 {
        return 0;
    }
    match requested {
        None => 8,
        Some(s) => s.parse().ok().filter(|&n| n <= 8).unwrap_or(0),
    }
}

pub(crate) enum PleWorkers {
    Legacy,
    Inline,
    Team(rayon_core::ThreadPool),
}

impl PleWorkers {
    pub(crate) fn new(size: usize) -> Self {
        match size {
            0 => Self::Legacy,
            1 => Self::Inline,
            n => match rayon_core::ThreadPoolBuilder::new()
                .num_threads(n - 1)
                .thread_name(|i| format!("ple-{i}"))
                .build()
            {
                Ok(pool) => Self::Team(pool),
                Err(err) => {
                    eprintln!("PLE workers unavailable, gathering inline: {err}");
                    Self::Inline
                }
            },
        }
    }

    pub(crate) fn gather(
        &self,
        ngrams: &Ngrams,
        rows: &[Row],
        table: NgramTable<'_>,
        dst: &mut [u16],
        mut cancelled: impl FnMut() -> bool,
    ) -> bool {
        // With page hints enabled, split a short decode into jobs of four
        // rows (up to 64 random probes). This keeps eight workers busy at
        // 32 rows. Small batches on fully resident tables stay inline.
        let tile = match (self, table, rows.len()) {
            (Self::Team(_), NgramTable::Split(_, _, Some(_)), 24..=256) => 4,
            (Self::Legacy, _, _) | (_, _, 0..=255) => {
                return ngrams.gather_table(rows, table, dst, cancelled);
            }
            _ => 64,
        };
        assert_eq!(dst.len(), rows.len() * WORDS);
        let mut blocks = rows.chunks(tile).zip(dst.chunks_mut(tile * WORDS));
        let Self::Team(pool) = self else {
            return blocks.all(|(input, out)| {
                if cancelled() {
                    return false;
                }
                ngrams.gather_block(input, table, out);
                true
            });
        };
        // The CUDA thread owns the cancellation callback. Bound outstanding
        // work and use the caller when helpers are busy. A cancelled scope
        // still drains all borrowed jobs before the pinned buffer is reused.
        let busy = AtomicUsize::new(0);
        let limit = pool.current_num_threads();
        pool.in_place_scope(|scope| {
            let busy = &busy;
            while let Some((input, out)) = blocks.next() {
                if cancelled() {
                    return false;
                }
                if blocks.len() == 0 || busy.load(Ordering::Relaxed) >= limit {
                    ngrams.gather_block(input, table, out);
                } else {
                    busy.fetch_add(1, Ordering::Relaxed);
                    scope.spawn(move |_| {
                        ngrams.gather_block(input, table, out);
                        busy.fetch_sub(1, Ordering::Relaxed);
                    });
                }
            }
            true
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::{NgramTable, Ngrams, Row, WORDS};

    #[test]
    fn pool_is_bounded_and_only_automatic_for_official_h20() {
        assert_eq!(team_size(78, true, None), 8);
        for (sms, official) in [(78, false), (0, true), (132, true)] {
            assert_eq!(team_size(sms, official, None), 0);
        }
        for n in 0..=8 {
            assert_eq!(team_size(78, true, Some(&n.to_string())), n);
        }
        for invalid in ["9", "-2", "", "bogus"] {
            assert_eq!(team_size(78, true, Some(invalid)), 0);
        }
    }

    #[test]
    fn repeated_gathers_match_contiguous_reference_and_fence_cancellation() {
        let g = Ngrams {
            factors: [-219, 87911, i64::MAX],
            sizes: [37; 16],
            offsets: std::array::from_fn(|i| i as i64 * 37),
        };
        let src: Vec<u8> = (0..16 * 37 * 128)
            .map(|i| (i * 33 + i / 128) as u8)
            .collect();
        let maps: Vec<_> = src
            .chunks(65 * 128)
            .map(|s| {
                let mut m = memmap2::MmapMut::map_anon(s.len()).unwrap();
                m.copy_from_slice(s);
                m.make_read_only().unwrap()
            })
            .collect();
        let lut: [u16; 256] = std::array::from_fn(|i| (i as u16).wrapping_mul(49157));
        let table = NgramTable::Split(&maps, &lut, None);
        let history: Vec<_> = (0..2179).map(|i| (i * 37 + i / 13) % 313).collect();
        let rows: Vec<_> = (0..history.len())
            .map(|i| Row::from_history(i % 64, &history, i).unwrap())
            .collect();
        let mut expected = vec![0; rows.len() * WORDS];
        g.gather_block(&rows, NgramTable::Fp8(&src, &lut), &mut expected);
        #[cfg(target_os = "linux")]
        {
            let hints = super::super::PleHints::new(&maps).unwrap();
            let cold = NgramTable::Split(&maps, &lut, Some(&hints));
            for n in [0, 1, 2, 4, 8] {
                let workers = PleWorkers::new(n);
                for len in [
                    0usize, 1, 23, 24, 25, 32, 41, 64, 65, 96, 127, 128, 129, 223, 255, 256, 257,
                    2048,
                ] {
                    let mut output = vec![0xc381; len * WORDS + 2];
                    let dst = &mut output[1..=len * WORDS];
                    let mut polls = 0;
                    let tile = if n >= 2 && (24..=256).contains(&len) {
                        4
                    } else {
                        64
                    };
                    assert!(workers.gather(&g, &rows[..len], cold, dst, || {
                        polls += 1;
                        false
                    }));
                    assert_eq!(dst, &expected[..len * WORDS]);
                    assert_eq!(polls, len.div_ceil(tile), "cold rows={len}, team={n}");
                    if len > tile {
                        let mut ticks = 0;
                        assert!(!workers.gather(&g, &rows[..len], cold, dst, || {
                            ticks += 1;
                            ticks == 2
                        }));
                        assert_eq!(ticks, 2);
                    }
                    assert_eq!((output[0], *output.last().unwrap()), (0xc381, 0xc381));
                }
            }
        }
        for n in [0, 1, 2, 8] {
            let workers = PleWorkers::new(n);
            for len in [0usize, 1, 255, 256, 513, 2179, 1024, 260] {
                let mut output = vec![0x4321; len * WORDS + 2];
                let dst = &mut output[1..=len * WORDS];
                if len >= 256 {
                    let mut polls = 0;
                    assert!(!workers.gather(&g, &rows[..len], table, dst, || {
                        polls += 1;
                        polls == 3
                    }));
                    assert_eq!(polls, 3);
                    dst.fill(0x4321);
                }
                let mut polls = 0;
                assert!(workers.gather(&g, &rows[..len], table, dst, || {
                    polls += 1;
                    false
                }));
                assert_eq!(polls, len.div_ceil(64));
                assert_eq!(dst, &expected[..len * WORDS]);
                assert_eq!((output[0], *output.last().unwrap()), (0x4321, 0x4321));
            }
        }
    }
}
