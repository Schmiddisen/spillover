//! Matrix multiplication for processors with AVX but without FMA, such as Intel's of 2011
//! and 2012. The library used otherwise takes one number at a time on them.

use std::arch::x86_64::*;
use std::cell::RefCell;

/// Rows and columns of the result made at once: as many as fit into the 16 registers.
const TALL: usize = 6;
const WIDE: usize = 16;
/// Numbers summed in one go, so that a strip of `b` stays in the first cache.
const DEEP: usize = 256;
/// Columns of `b` packed at a time, for the second and third.
const BROAD: usize = 512;

thread_local!(static PACKED: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) });

pub fn wanted() -> bool {
    is_x86_feature_detected!("avx") && !is_x86_feature_detected!("fma")
}

/// `out` (+)= scale · a · b. Steps are between rows, and for `b` between rows and columns.
///
/// # Safety
/// The processor must have AVX, and all places must lie in the matrices.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx")]
pub unsafe fn multiply(m: usize, n: usize, k: usize, out: *mut f32, out_step: usize, add: bool, a: *const f32, a_step: usize, b: *const f32, b_steps: (usize, usize), scale: f32) {
    PACKED.with_borrow_mut(|packed| {
        packed.resize(DEEP * BROAD, 0.0);
        for left in (0..n).step_by(BROAD) {
            let columns = BROAD.min(n - left);
            for first in (0..k).step_by(DEEP) {
                let deep = DEEP.min(k - first);
                // SAFETY: promised by the caller, and strips end within `packed`.
                unsafe {
                    for (strip, to) in (0..columns).step_by(WIDE).zip(packed.chunks_exact_mut(deep * WIDE)) {
                        let wide = WIDE.min(columns - strip);
                        let from = b.add(first * b_steps.0 + (left + strip) * b_steps.1);
                        for (i, to) in to.as_chunks_mut::<WIDE>().0.iter_mut().enumerate() {
                            for (j, to) in to.iter_mut().enumerate() {
                                *to = if j < wide { *from.add(i * b_steps.0 + j * b_steps.1) } else { 0.0 };
                            }
                        }
                    }
                    for top in (0..m).step_by(TALL) {
                        let tall = TALL.min(m - top);
                        let a = a.add(top * a_step + first);
                        for strip in (0..columns).step_by(WIDE) {
                            let wide = WIDE.min(columns - strip);
                            let b = packed.as_ptr().add(strip * deep);
                            let out = out.add(top * out_step + left + strip);
                            let add = add || first > 0;
                            match tall {
                                6 => tile::<6>(deep, wide, out, out_step, add, a, a_step, b, scale),
                                5 => tile::<5>(deep, wide, out, out_step, add, a, a_step, b, scale),
                                4 => tile::<4>(deep, wide, out, out_step, add, a, a_step, b, scale),
                                3 => tile::<3>(deep, wide, out, out_step, add, a, a_step, b, scale),
                                2 => tile::<2>(deep, wide, out, out_step, add, a, a_step, b, scale),
                                _ => tile::<1>(deep, wide, out, out_step, add, a, a_step, b, scale),
                            }
                        }
                    }
                }
            }
        }
    });
}

/// `R` rows and up to [`WIDE`] columns of the result, from a packed strip of `b`.
///
/// # Safety
/// As for [`multiply`].
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx")]
unsafe fn tile<const R: usize>(deep: usize, wide: usize, out: *mut f32, out_step: usize, add: bool, a: *const f32, a_step: usize, b: *const f32, scale: f32) {
    let mut sums = [[_mm256_setzero_ps(); 2]; R];
    // SAFETY: promised by the caller.
    unsafe {
        for i in 0..deep {
            let (left, right) = (_mm256_loadu_ps(b.add(i * WIDE)), _mm256_loadu_ps(b.add(i * WIDE + 8)));
            for (r, sum) in sums.iter_mut().enumerate() {
                let x = _mm256_broadcast_ss(&*a.add(r * a_step + i));
                sum[0] = _mm256_add_ps(sum[0], _mm256_mul_ps(x, left));
                sum[1] = _mm256_add_ps(sum[1], _mm256_mul_ps(x, right));
            }
        }
        let scale = _mm256_set1_ps(scale);
        for (r, sum) in sums.into_iter().enumerate() {
            let out = out.add(r * out_step);
            let sum = sum.map(|s| _mm256_mul_ps(s, scale));
            if wide == WIDE {
                for (h, s) in sum.into_iter().enumerate() {
                    let out = out.add(h * 8);
                    _mm256_storeu_ps(out, if add { _mm256_add_ps(_mm256_loadu_ps(out), s) } else { s });
                }
            } else {
                let mut row = [0f32; WIDE];
                _mm256_storeu_ps(row.as_mut_ptr(), sum[0]);
                _mm256_storeu_ps(row.as_mut_ptr().add(8), sum[1]);
                for (j, s) in row[..wide].iter().enumerate() {
                    *out.add(j) = if add { *out.add(j) + s } else { *s };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_agrees_with_plain_sums() {
        if !is_x86_feature_detected!("avx") {
            return;
        }
        let number = |i: usize| ((i * 7919 + 13) % 201) as f32 / 100.0 - 1.0;
        for (m, n, k) in [(1, 1, 1), (6, 16, 256), (7, 17, 257), (13, 530, 300), (5, 40, 3)] {
            for turned in [false, true] {
                for add in [false, true] {
                    let (out_step, a_step) = (n + 3, k + 2);
                    let a: Vec<f32> = (0..m * a_step).map(number).collect();
                    let b: Vec<f32> = (0..n * k).map(|i| number(i + 5)).collect();
                    let steps = if turned { (1, k) } else { (n, 1) };
                    let before: Vec<f32> = (0..m * out_step).map(|i| number(i + 9)).collect();
                    let mut out = before.clone();
                    // SAFETY: the matrices were made to these sizes.
                    unsafe { multiply(m, n, k, out.as_mut_ptr(), out_step, add, a.as_ptr(), a_step, b.as_ptr(), steps, 0.5) };
                    for (i, (out, before)) in out.iter().zip(&before).enumerate() {
                        let (r, c) = (i / out_step, i % out_step);
                        let sum: f32 = if c < n { (0..k).map(|j| a[r * a_step + j] * b[j * steps.0 + c * steps.1]).sum::<f32>() * 0.5 } else { 0.0 };
                        let want = if c < n && !add { sum } else { before + sum };
                        assert!((out - want).abs() < 1e-3, "{m} {n} {k} {turned} {add} at {r} {c}: {out}, not {want}");
                    }
                }
            }
        }
    }
}
