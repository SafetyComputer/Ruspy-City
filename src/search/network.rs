//! Fixed-point inference. Parameters and hidden activations use 10 fractional
//! bits. The final dot product keeps all 20 until conversion to search units.
pub(super) struct Network {
    weight: [[i16; 32]; 32],
    bias: [i32; 16],
    output: [i32; 16],
    offset: i32,
}

impl Network {
    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    #[inline]
    fn scalar(&self, features: &[[i32; 32]; 2]) -> [i32; 16] {
        let mut hidden = self.bias;
        for (row, pair) in self
            .weight
            .iter()
            .zip(features.as_flattened().chunks_exact(2))
        {
            for (h, w) in hidden.iter_mut().zip(row.chunks_exact(2)) {
                *h += i32::from(w[0]) * pair[0] + i32::from(w[1]) * pair[1];
            }
        }
        hidden
    }

    // Interleave a pair of feature rows so PMADDWD computes two products
    // per neuron in parallel. The transpose is done at compile time.
    pub(super) const fn new(
        bias: [i32; 16],
        weight: [[i16; 16]; 64],
        output: [i32; 16],
        offset: i32,
    ) -> Self {
        let mut result = [[0; 32]; 32];
        let mut i = 0;
        while i < 64 {
            let mut j = 0;
            while j < 16 {
                result[i / 2][2 * j + i % 2] = weight[i][j];
                j += 1;
            }
            i += 1;
        }
        Self {
            weight: result,
            bias,
            output,
            offset,
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline]
    fn vector(&self, features: &[[i32; 32]; 2]) -> [i32; 16] {
        use std::arch::x86_64::*;
        // SAFETY: AVX2 is enabled for this build. Each unaligned load or
        // store covers one 32-byte half of a fixed-size 64-byte array.
        unsafe {
            let mut lo = _mm256_loadu_si256(self.bias.as_ptr().cast());
            let mut hi = _mm256_loadu_si256(self.bias.as_ptr().add(8).cast());
            for (row, pair) in self
                .weight
                .iter()
                .zip(features.as_flattened().chunks_exact(2))
            {
                let v = _mm256_set1_epi32((pair[0] & 0xffff) | (pair[1] << 16));
                let a = _mm256_loadu_si256(row.as_ptr().cast());
                let b = _mm256_loadu_si256(row.as_ptr().add(16).cast());
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(v, a));
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(v, b));
            }
            let mut out = [0; 16];
            _mm256_storeu_si256(out.as_mut_ptr().cast(), lo);
            _mm256_storeu_si256(out.as_mut_ptr().add(8).cast(), hi);
            out
        }
    }

    #[inline]
    pub(super) fn score(&self, features: [[i32; 32]; 2], scale: i32) -> i32 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let hidden = self.vector(&features);
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        let hidden = self.scalar(&features);
        let mut total = i64::from(self.offset);
        for (&h, &w) in hidden.iter().zip(&self.output) {
            total += i64::from(h.max(0)) * i64::from(w);
        }
        ((total * i64::from(scale)) >> 20).clamp(-12000, 12000) as i32
    }

    #[cfg(test)]
    pub(super) fn check_inference(&self, features: &[[i32; 32]; 2]) {
        let hidden = self.scalar(features);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        assert_eq!(self.vector(features), hidden);
        let mut sum = i64::from(self.offset);
        for (h, w) in hidden.into_iter().zip(self.output) {
            sum += i64::from(h.max(0)) * i64::from(w);
        }
        let want = (sum * 200).div_euclid(1 << 20).clamp(-12000, 12000);
        assert_eq!(i64::from(self.score(*features, 200)), want);
    }
}
