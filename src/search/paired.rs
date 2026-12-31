//! Score two child positions in parallel, without changing the ordering key.
use super::{balance, Position};

impl Position {
    #[inline]
    pub(super) fn evaluate_pair(self, other: Self) -> [i32; 2] {
        use std::arch::x86_64::*;
        // SAFETY: this module is only compiled for an AVX2 target.
        // Each 128-bit half holds one board. The player swap is lane-local.
        // There are no pointer operations or assumptions about alignment.
        unsafe {
            let swap = |x| _mm256_shuffle_epi32::<0x4e>(x);
            let union = |x| _mm256_or_si256(x, swap(x));
            let pack = |a: u64, b: u64| _mm256_set_epi64x(b as i64, b as i64, a as i64, a as i64);
            let r = pack(self.right, other.right);
            let d = pack(self.down, other.down);
            let mut x = _mm256_set_epi64x(
                1i64 << other.them,
                1i64 << other.us,
                1i64 << self.them,
                1i64 << self.us,
            );
            let blocked = swap(x);
            let zero = _mm256_setzero_si256();
            let (mut px, mut one, mut two, mut three) = (zero, zero, zero, zero);
            let mut step = || {
                let right = _mm256_slli_epi64::<1>(_mm256_and_si256(x, r));
                let left = _mm256_and_si256(_mm256_srli_epi64::<1>(x), r);
                let down = _mm256_slli_epi64::<8>(_mm256_and_si256(x, d));
                let up = _mm256_and_si256(_mm256_srli_epi64::<8>(x), d);
                let added =
                    _mm256_or_si256(_mm256_or_si256(right, left), _mm256_or_si256(down, up));
                let nx = _mm256_andnot_si256(blocked, _mm256_or_si256(x, added));
                let ny = swap(nx);
                // Leads of at least one, two and three individual steps.
                one = _mm256_or_si256(one, _mm256_andnot_si256(ny, nx));
                two = _mm256_or_si256(two, _mm256_andnot_si256(ny, x));
                three = _mm256_or_si256(three, _mm256_andnot_si256(ny, px));
                let done = _mm256_testz_si256(
                    _mm256_xor_si256(union(x), union(px)),
                    _mm256_set1_epi64x(-1),
                ) != 0;
                px = x;
                x = nx;
                (nx, done)
            };

            let (x1, _) = step();
            let (x2, _) = step();
            let (x3, _) = step();
            let mut early = _mm256_andnot_si256(swap(x3), x3);
            // Continue until both floods have settled. Extra propagation
            // cannot change masks once all arrival margins are classified.
            let final_x = loop {
                step();
                step();
                let (v, done) = step();
                early = _mm256_or_si256(early, _mm256_andnot_si256(swap(v), v));
                if done {
                    break v;
                }
            };
            let get = |lane: bool, p: Self| {
                let ext = |v| {
                    if lane {
                        _mm256_extracti128_si256::<1>(v)
                    } else {
                        _mm256_castsi256_si128(v)
                    }
                };
                let low = |v| _mm_cvtsi128_si64(ext(v)) as u64;
                let high = |v| _mm_extract_epi64::<1>(ext(v)) as u64;
                let diff = |v| balance(low(v), high(v));
                let resilience = p.cycles(low(one)) - p.cycles(high(one));
                4 * (diff(x1) + diff(x2))
                    + 6 * diff(x3)
                    + 12 * (low(final_x) | high(final_x)).count_ones() as i32
                    + 8 * low(early).count_ones() as i32
                    - 32 * high(early).count_ones() as i32
                    + 90 * resilience
                    + 11 * diff(one)
                    + 10 * diff(two)
                    + 14 * diff(three)
            };
            [get(false, self), get(true, other)]
        }
    }
}
