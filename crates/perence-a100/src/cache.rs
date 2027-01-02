use anyhow::{Context, Result, ensure};
use qwen4_core::VOCAB_SIZE;
use qwen4_server::qwen4_tokenizer::ENDOFTEXT_ID;
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{
            TrySendError::{Disconnected, Full},
            sync_channel,
        },
    },
};

pub const PAGE: usize = 256;
pub const LIMIT: usize = 1 << 20;
pub const WORDS: usize = 2048;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub slot: i32,
    pub pos: i32,
    pub rope: i32,
    pub token: i32,
    pub prev: i32,
    pub prev2: i32,
    pub vision: i32,
    pub axes: i32,
}

impl Row {
    pub fn from_history(slot: usize, history: &[i32], pos: usize) -> Result<Self> {
        let token = *history.get(pos).context("missing token")?;
        ensure!(
            pos < LIMIT && (0..VOCAB_SIZE as i32).contains(&token),
            "invalid token or position"
        );
        let prev = if pos > 0 {
            history[pos - 1]
        } else {
            ENDOFTEXT_ID
        };
        let prev2 = if pos > 1 && prev != ENDOFTEXT_ID {
            history[pos - 2]
        } else {
            ENDOFTEXT_ID
        };
        Ok(Self {
            slot: slot.try_into()?,
            pos: pos as i32,
            rope: pos as i32,
            token,
            prev,
            prev2,
            vision: -1,
            axes: 0,
        })
    }
}

pub struct Ngrams {
    pub factors: [i64; 3],
    pub sizes: [i64; 16],
    pub offsets: [i64; 16],
}

#[cfg(all(target_os = "linux", any(feature = "native", test)))]
pub(crate) use crate::resident::PleHints;
#[cfg(all(not(target_os = "linux"), any(feature = "native", test)))]
pub(crate) type PleHints = ();

// The FP8 table stays memory-mapped. A single 512-byte table holds all
// possible BF16 results for the checkpoint's scalar dequantization factor.
#[derive(Clone, Copy)]
pub(crate) enum NgramTable<'a> {
    Bf16(&'a [u16]),
    #[cfg(any(feature = "native", test))]
    Fp8(&'a [u8], &'a [u16; 256]),
    #[cfg(any(feature = "native", test))]
    Split(&'a [memmap2::Mmap], &'a [u16; 256], Option<&'a PleHints>),
}

#[cfg(any(feature = "native", test))]
pub(crate) fn fp8_ngram_lut(scale: f32) -> [u16; 256] {
    std::array::from_fn(|i| {
        let x = qwen4_kernels::decode_fp8_e4m3(i as u8);
        half::bf16::from_f32(x * scale).to_bits()
    })
}

#[cfg(any(feature = "native", test))]
fn decode_row(out: &mut [u16; 128], row: &[u8], lut: &[u16; 256]) {
    for (elem, &code) in out.iter_mut().zip(row) {
        *elem = lut[code as usize];
    }
}

#[cfg(any(feature = "native", test))]
fn split_row(maps: &[memmap2::Mmap], addr: usize) -> (&memmap2::Mmap, usize) {
    let stride = maps[0].len();
    let start = addr * 128;
    (&maps[start / stride], start % stride)
}

#[cfg(all(target_arch = "x86_64", any(feature = "native", test)))]
mod fp8_rows;

#[cfg(any(feature = "native", test))]
pub(crate) mod ple_workers;

#[cfg(all(target_os = "linux", any(feature = "native", test)))]
pub(crate) mod ple_ahead;

impl Ngrams {
    pub fn indices(&self, r: &Row, ids: &mut [usize; 16]) {
        let a = self.factors[0].wrapping_mul(i64::from(r.token))
            ^ self.factors[1].wrapping_mul(i64::from(r.prev));
        let b = a ^ self.factors[2].wrapping_mul(i64::from(r.prev2));
        for (j, id) in ids.iter_mut().enumerate() {
            *id =
                (self.offsets[j] + (if j < 8 { a } else { b }).rem_euclid(self.sizes[j])) as usize;
        }
    }

    fn gather_block(&self, rows: &[Row], table: NgramTable<'_>, dst: &mut [u16]) {
        const TILE: usize = 16;
        let dst = dst.as_chunks_mut::<128>().0;
        let mut addresses = [[0usize; 16]; TILE];
        for (input, output) in rows.chunks(TILE).zip(dst.chunks_mut(TILE * 16)) {
            for (r, addr) in input.iter().zip(&mut addresses) {
                self.indices(r, addr);
            }
            // Submit the next tile as a bounded group of file page hints.
            // Never use stale addresses from the partially filled last tile.
            #[cfg(all(target_os = "linux", any(feature = "native", test)))]
            if let NgramTable::Split(maps, _, Some(hints)) = table {
                for &addr in addresses[..input.len()].as_flattened() {
                    let start = addr * 128;
                    let stride = maps[0].len();
                    let (segment, pos) = (start / stride, start % stride);
                    if hints.claim(segment, pos) {
                        crate::resident::hint_ple(&maps[segment], pos);
                    }
                }
            }
            #[cfg(all(target_arch = "x86_64", any(feature = "native", test)))]
            if !matches!(table, NgramTable::Bf16(_))
                && fp8_rows::gather(addresses[..input.len()].as_flattened(), output, table)
            {
                continue;
            }
            for (out, &addr) in output.iter_mut().zip(addresses.as_flattened()) {
                let start = addr * 128;
                match table {
                    NgramTable::Bf16(src) => out.copy_from_slice(&src[start..start + 128]),
                    #[cfg(any(feature = "native", test))]
                    NgramTable::Fp8(src, lut) => decode_row(out, &src[start..start + 128], lut),
                    #[cfg(any(feature = "native", test))]
                    NgramTable::Split(maps, lut, _) => {
                        let (map, local) = split_row(maps, addr);
                        decode_row(out, &map[local..local + 128], lut);
                    }
                }
            }
        }
    }

    pub fn gather_rows(
        &self,
        rows: &[Row],
        table: &[u16],
        dst: &mut [u16],
        cancelled: impl FnMut() -> bool,
    ) -> bool {
        self.gather_table(rows, NgramTable::Bf16(table), dst, cancelled)
    }

    pub(crate) fn gather_table(
        &self,
        rows: &[Row],
        table: NgramTable<'_>,
        dst: &mut [u16],
        mut cancelled: impl FnMut() -> bool,
    ) -> bool {
        assert_eq!(dst.len(), rows.len() * WORDS);
        let blocks = rows.chunks(64).zip(dst.chunks_mut(64 * WORDS));
        if rows.len() < 256 {
            for (block, slice) in blocks {
                if cancelled() {
                    return false;
                }
                self.gather_block(block, table, slice);
            }
            return true;
        }
        if cancelled() {
            return false;
        }
        let helpers = rows.len().div_ceil(256).clamp(2, 8) - 1;
        let stopped = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let (tx, rx) = sync_channel::<(&[Row], &mut [u16])>(helpers);
            let queue = Arc::new(Mutex::new(rx));
            for _ in 0..helpers {
                let rx = Arc::clone(&queue);
                let stopped = &stopped;
                let worker = move || loop {
                    let Ok((block, slice)) = rx.lock().unwrap().recv() else {
                        break;
                    };
                    if stopped.load(Ordering::Relaxed) {
                        break;
                    }
                    self.gather_block(block, table, slice);
                };
                if std::thread::Builder::new()
                    .spawn_scoped(scope, worker)
                    .is_err()
                {
                    break;
                }
            }
            drop(queue);
            for (i, job) in blocks.enumerate() {
                if i != 0 && cancelled() {
                    stopped.store(true, Ordering::Relaxed);
                    return false;
                }
                if let Err(Full((block, slice)) | Disconnected((block, slice))) = tx.try_send(job) {
                    self.gather_block(block, table, slice);
                }
            }
            true
        })
    }
}

#[derive(Default)]
struct Slot {
    pages: Vec<i32>,
    len: usize,
}

pub struct Pool {
    slots: Vec<Slot>,
    free: BinaryHeap<Reverse<i32>>,
    refs: Vec<u32>,
}

pub struct Update<'a> {
    pub start: usize,
    pub pages: &'a [i32],
    pub tail: Option<(i32, i32)>,
}

impl Pool {
    pub fn new(slots: usize, capacity: usize) -> Result<Self> {
        Self::reserve(slots, capacity, 0)
    }

    pub fn hopper(slots: usize, capacity: usize) -> Result<Self> {
        let tail = if capacity == LIMIT && slots > 1 {
            64
        } else {
            0
        };
        Self::reserve(slots, capacity, tail)
    }

    fn reserve(slots: usize, capacity: usize, tail: usize) -> Result<Self> {
        ensure!(
            (1..=256).contains(&slots)
                && (PAGE..=LIMIT).contains(&capacity)
                && capacity.is_multiple_of(PAGE),
            "invalid page pool geometry"
        );
        let n = capacity / PAGE + tail;
        Ok(Self {
            slots: (0..slots).map(|_| Slot::default()).collect(),
            free: (0..n as i32).map(Reverse).collect(),
            refs: vec![0; n],
        })
    }
    #[cfg(feature = "native")]
    pub(crate) fn pages(&self, slot: usize) -> &[i32] {
        &self.slots[slot].pages
    }

    pub fn len(&self, slot: usize) -> usize {
        self.slots[slot].len
    }
    pub fn available(&self) -> usize {
        self.free.len() * PAGE
    }
    pub fn extend(&mut self, slot: usize, len: usize) -> Result<Update<'_>> {
        let s = self.slots.get_mut(slot).context("unknown slot")?;
        ensure!(len >= s.len && len <= LIMIT, "invalid sequence length");
        let start = s.pages.len();
        let extra = len.div_ceil(PAGE) - start;
        ensure!(self.free.len() >= extra, "attention capacity exhausted");
        for _ in 0..extra {
            let Reverse(p) = self.free.pop().unwrap();
            self.refs[p as usize] = 1;
            s.pages.push(p);
        }
        s.len = len;
        Ok(Update {
            start,
            pages: &s.pages[start..],
            tail: None,
        })
    }
    pub fn fork(&mut self, src: usize, dst: usize) -> Result<Update<'_>> {
        ensure!(
            src != dst && self.slots.get(dst).is_some_and(|s| s.len == 0),
            "fork destination must be empty"
        );
        let s = self.slots.get(src).context("unknown slot")?;
        let len = s.len;
        let full = len / PAGE;
        let tail = if !len.is_multiple_of(PAGE) {
            Some((
                s.pages[full],
                self.free.pop().context("no page for mutable tail")?.0,
            ))
        } else {
            None
        };
        let mut pages = s.pages[..full].to_vec();
        for &p in &pages {
            self.refs[p as usize] += 1;
        }
        if let Some((_, p)) = tail {
            pages.push(p);
            self.refs[p as usize] = 1;
        }
        self.slots[dst] = Slot { pages, len };
        Ok(Update {
            start: 0,
            pages: &self.slots[dst].pages,
            tail,
        })
    }
    pub fn rewind(&mut self, slot: usize, len: usize) -> Result<Vec<i32>> {
        let s = self.slots.get_mut(slot).context("unknown slot")?;
        ensure!(len <= s.len, "cannot rewind past end");
        if !len.is_multiple_of(PAGE) {
            ensure!(
                self.refs[s.pages[len / PAGE] as usize] == 1,
                "cannot overwrite a shared prefix"
            );
        }
        s.len = len;
        let mut scrub = Vec::new();
        for p in s.pages.drain(len.div_ceil(PAGE)..) {
            let n = &mut self.refs[p as usize];
            *n -= 1;
            if *n == 0 {
                self.free.push(Reverse(p));
                scrub.push(p);
            }
        }
        Ok(scrub)
    }
    pub fn release(&mut self, slot: usize) -> Result<Vec<i32>> {
        self.rewind(slot, 0)
    }
}

#[cfg(test)]
mod fp8_table_tests {
    use super::*;
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vector_lookup_preserves_all_codes_and_partial_shards() {
        // Deliberately use an arbitrary LUT, including NaNs and sign bits.
        let lut: [u16; 256] = std::array::from_fn(|i| (i as u16).wrapping_mul(0x9e37));
        let src: Vec<u8> = (0..(9 * 128))
            .map(|i| ((i * 113 + i / 256) % 256) as u8)
            .collect();
        let maps: Vec<_> = src
            .chunks(4 * 128)
            .map(|chunk| {
                let mut map = memmap2::MmapMut::map_anon(chunk.len()).unwrap();
                map.copy_from_slice(chunk);
                map.make_read_only().unwrap()
            })
            .collect();
        let packed = NgramTable::Fp8(&src, &lut);
        let split = NgramTable::Split(&maps, &lut, None);
        let codes: Vec<_> = (0..256).map(|i| (i * 7) % 9).collect();
        for count in [1, 2, 4, 15, 16, 17, 31, 32, 33, 64, 128, 240, 256] {
            let addresses = &codes[..count];
            let mut buf = vec![0x5555; 2 + addresses.len() * 128];
            for table in [packed, split] {
                buf.fill(0x5555);
                if std::env::var_os("PERENCE_PLE_VECTOR").as_deref()
                    == Some(std::ffi::OsStr::new("0"))
                {
                    let rows = buf[1..1 + addresses.len() * 128].as_chunks_mut::<128>().0;
                    assert!(!fp8_rows::gather(addresses, rows, table));
                    assert!(buf.iter().all(|&x| x == 0x5555));
                    continue;
                }
                let rows = buf[1..1 + addresses.len() * 128].as_chunks_mut::<128>().0;
                if !fp8_rows::gather(addresses, rows, table) {
                    assert!(
                        !is_x86_feature_detected!("avx512vbmi")
                            || !is_x86_feature_detected!("avx512bw")
                    );
                    continue;
                }
                for (&id, actual) in addresses.iter().zip(rows) {
                    let mut reference = [0; 128];
                    decode_row(&mut reference, &src[id * 128..id * 128 + 128], &lut);
                    assert_eq!(*actual, reference);
                }
                assert_eq!(buf[0], 0x5555);
                assert_eq!(buf.last(), Some(&0x5555));
            }
        }
    }

    #[test]
    fn official_lookup_keeps_history_order_and_cancellation() {
        let n = Ngrams {
            factors: [1, 2, 4],
            sizes: [2; 16],
            offsets: [0; 16],
        };
        let src: Vec<u8> = [vec![0x38; 128], vec![0xc0; 128]].concat();
        let lut = fp8_ngram_lut(0.5);
        let rows: Vec<_> = (0..513)
            .map(|i| Row::from_history(0, &[i % 2], 0).unwrap())
            .collect();
        let mut out = vec![0; rows.len() * WORDS];
        let table = NgramTable::Fp8(&src, &lut);
        assert!(!n.gather_table(&rows, table, &mut out, || true));
        assert!(n.gather_table(&rows, table, &mut out, || false));
        for (i, word) in out.as_chunks::<WORDS>().0.iter().enumerate() {
            let expected = if i % 2 == 0 { 0x3f00 } else { 0xbf80 };
            assert!(word.iter().all(|v| *v == expected));
        }
    }
}

#[cfg(test)]
#[test]
fn split_ple_rows_match_the_contiguous_table() {
    use memmap2::MmapMut;
    let source: Vec<u8> = (0..6).flat_map(|r| [0x30 + r; 128]).collect();
    let maps: Vec<_> = source
        .as_chunks::<256>()
        .0
        .iter()
        .map(|chunk| {
            let mut m = MmapMut::map_anon(256).unwrap();
            m.copy_from_slice(chunk);
            m.make_read_only().unwrap()
        })
        .collect();
    let lut = fp8_ngram_lut(0.5);
    let n = Ngrams {
        factors: [1, 2, 4],
        sizes: [6; 16],
        offsets: [0; 16],
    };
    let rows: Vec<_> = (0..6)
        .map(|i| Row::from_history(0, &[i], 0).unwrap())
        .collect();
    let mut expected = vec![0; WORDS * rows.len()];
    let mut actual = expected.clone();
    n.gather_block(&rows, NgramTable::Fp8(&source, &lut), &mut expected);
    #[cfg(target_os = "linux")]
    let hints = PleHints::new(&maps);
    #[cfg(not(target_os = "linux"))]
    let hints: Option<PleHints> = None;
    for hint in [None, hints.as_ref()] {
        actual.fill(0);
        n.gather_block(&rows, NgramTable::Split(&maps, &lut, hint), &mut actual);
        assert_eq!(actual, expected);
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn cold_hints_follow_logical_ple_rows_across_segments() {
    use memmap2::MmapMut;
    let maps: Vec<_> = (0..3)
        .map(|i| {
            let mut m = MmapMut::map_anon(256).unwrap();
            m[..128].fill(2 * i);
            m[128..].fill(2 * i + 1);
            m.make_read_only().unwrap()
        })
        .collect();
    for id in 0..6 {
        let (map, pos) = split_row(&maps, id);
        assert_eq!(map[pos], id as u8);
        assert_eq!(pos, 128 * (id % 2));
        crate::resident::hint_ple(map, pos);
        assert_eq!(map[pos + 127], id as u8);
    }
}
