//! Expand exact FP8 table codes to the checkpoint's BF16 words without
//! performing any floating-point operations. Scalar lookup stays the fallback.
use super::{NgramTable, split_row};
use std::arch::x86_64::*;

pub(super) fn gather(
    addresses: &[usize],
    output: &mut [[u16; 128]],
    table: NgramTable<'_>,
) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| {
        is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("avx512bw")
            && std::env::var_os("PERENCE_PLE_VECTOR").as_deref() != Some(std::ffi::OsStr::new("0"))
    }) {
        return false;
    }
    assert_eq!(addresses.len(), output.len());
    // SAFETY: gate all calls on runtime CPU and OS support. A row is always
    // bounds-checked before its two vector loads, including on the last shard.
    unsafe {
        match table {
            NgramTable::Bf16(_) => return false,
            NgramTable::Fp8(src, lut) => expand(addresses, output, lut, |addr| {
                let offset = addr * 128;
                &src[offset..offset + 128]
            }),
            NgramTable::Split(maps, lut, _) => expand(addresses, output, lut, |addr| {
                let (map, offset) = split_row(maps, addr);
                &map[offset..offset + 128]
            }),
        }
    }
    true
}

#[target_feature(enable = "avx512vbmi,avx512bw")]
fn expand<'a>(
    addresses: &[usize],
    output: &mut [[u16; 128]],
    lut: &[u16; 256],
    read: impl Fn(usize) -> &'a [u8],
) {
    // Split each group of 64 LUT words into its low and high byte planes.
    let even = std::array::from_fn::<u8, 64, _>(|i| (i * 2) as u8);
    let odd = even.map(|i| i + 1);
    let even = unsafe { _mm512_loadu_si512(even.as_ptr().cast()) };
    let odd = unsafe { _mm512_loadu_si512(odd.as_ptr().cast()) };
    let planes = lut.as_chunks::<64>().0;
    let mut lo = [_mm512_setzero_si512(); 4];
    let mut hi = lo;
    for (i, part) in planes.iter().enumerate() {
        // SAFETY: each group spans exactly 128 bytes, with no alignment requirement.
        let a = unsafe { _mm512_loadu_si512(part.as_ptr().cast()) };
        let b = unsafe { _mm512_loadu_si512(part[32..].as_ptr().cast()) };
        lo[i] = _mm512_permutex2var_epi8(a, even, b);
        hi[i] = _mm512_permutex2var_epi8(a, odd, b);
    }
    // Prefetch independent random rows in small groups. The shards are not
    // required to start on cache line boundaries.
    const GROUP: usize = 32;
    let mut rows = [&[0u8; 128]; GROUP];
    for (ids, dst) in addresses.chunks(GROUP).zip(output.chunks_mut(GROUP)) {
        for (&id, slot) in ids.iter().zip(&mut rows) {
            *slot = read(id).try_into().unwrap();
            // SAFETY: all three offsets are within the checked 128-byte row.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(slot.as_ptr().cast());
                _mm_prefetch::<_MM_HINT_T0>(slot.as_ptr().add(64).cast());
                _mm_prefetch::<_MM_HINT_T0>(slot.as_ptr().add(127).cast());
            }
        }
        for (src, out) in rows.iter().zip(dst) {
            for (codes, words) in src
                .as_chunks::<64>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<64>().0)
            {
                // SAFETY: 64 codes and two 32-word halves have checked lengths.
                let x = unsafe { _mm512_loadu_si512(codes.as_ptr().cast()) };
                let sign = _mm512_movepi8_mask(x);
                let low = _mm512_mask_blend_epi8(
                    sign,
                    _mm512_permutex2var_epi8(lo[0], x, lo[1]),
                    _mm512_permutex2var_epi8(lo[2], x, lo[3]),
                );
                let high = _mm512_mask_blend_epi8(
                    sign,
                    _mm512_permutex2var_epi8(hi[0], x, hi[1]),
                    _mm512_permutex2var_epi8(hi[2], x, hi[3]),
                );
                // Unpack works within 128-bit lanes. Restore original order.
                let a = _mm512_unpacklo_epi8(low, high);
                let b = _mm512_unpackhi_epi8(low, high);
                let first =
                    _mm512_permutex2var_epi64(a, _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0), b);
                let last =
                    _mm512_permutex2var_epi64(a, _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4), b);
                unsafe {
                    _mm512_storeu_si512(words.as_mut_ptr().cast(), first);
                    _mm512_storeu_si512(words[32..].as_mut_ptr().cast(), last);
                }
            }
        }
    }
}
