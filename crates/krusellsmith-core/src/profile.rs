//! Exact conditional Gaussian scale profiling for the order-two closure.
//! Each lane is a different measurement SD / innovation SD. P is normalized
//! by innovation variance. It is independent of the overall fitted scale.
use crate::{perturb::Linear, Result};

const H: usize = 5;
const B: usize = 16;
type Row = [f64; B];
#[derive(Clone, Copy, Debug, Default)]
pub struct Estimate {
    pub sigma: f64,
    pub noise: f64,
    pub log_likelihood: f64,
}
pub struct OutputFilter {
    a: [[f64; H]; H],
    l: [f64; H],
}
impl OutputFilter {
    pub fn new(solution: &Linear) -> Result<Self> {
        let l = solution
            .output_loading()
            .try_into()
            .map_err(|_| "profile requires order two")?;
        if solution.transition.len() != H * H
            || (0..H - 1).any(|j| solution.transition[j * H + H - 1] != 0.)
        {
            return Err("expected five-state transition with exogenous AR(1)");
        }
        let a = std::array::from_fn(|i| std::array::from_fn(|j| solution.transition[j * H + i]));
        Ok(Self { a, l })
    }
    /// Four disjoint groups of candidates with a serial fallback for small grids.
    pub fn parallel(
        &self,
        data: &[Option<f64>],
        ratios: &[f64],
        out: &mut [Estimate],
    ) -> Result<()> {
        if ratios.len() != out.len() || ratios.len() < 4 * B {
            return self.profile(data, ratios, out);
        }
        let block = ratios.len().div_ceil(4 * B) * B;
        std::thread::scope(|scope| {
            let mut workers = Vec::with_capacity(3);
            let mut parts = ratios.chunks(block).zip(out.chunks_mut(block));
            let (first, dst) = parts.next().unwrap();
            for (r, chunk) in parts {
                workers.push(scope.spawn(move || self.profile(data, r, chunk)));
            }
            self.profile(data, first, dst)?;
            for worker in workers {
                worker.join().map_err(|_| "filter worker failed")??;
            }
            Ok(())
        })
    }
    /// Write one estimate per ratio in input order. No allocation per date or candidate.
    pub fn profile(
        &self,
        data: &[Option<f64>],
        ratios: &[f64],
        out: &mut [Estimate],
    ) -> Result<()> {
        if ratios.len() != out.len()
            || ratios.is_empty()
            || ratios.iter().any(|&r| r < 0. || !r.is_finite())
        {
            return Err("invalid profile grid");
        }
        let n = data.iter().flatten().count() as f64;
        if n == 0. {
            return Err("empty sample");
        }
        for (grid, results) in ratios.chunks(B).zip(out.chunks_mut(B)) {
            let r: Row = std::array::from_fn(|i| grid[i.min(grid.len() - 1)].powi(2));
            let mut x = [[0.; B]; H];
            let mut p = [[[0.; B]; H]; H];
            let mut ss = [0.; B];
            let mut logdet = [0.; B];
            let mut product = [1.; B];
            for obs in data {
                let mut tmp = [[[0.; B]; H]; H];
                let mut next = [[0.; B]; H];
                // The exogenous AR(1) has only one nonzero transition
                // coefficient. Cov(A_i x, rho * TFP) needs just one column.
                let rho = self.a[H - 1][H - 1];
                for i in 0..H - 1 {
                    for k in 0..H {
                        axpy(&mut next[i], self.a[i][k], &x[k]);
                        for j in 0..H {
                            axpy(&mut tmp[i][j], self.a[i][k], &p[k][j]);
                        }
                    }
                }
                axpy(&mut next[H - 1], rho, &x[H - 1]);
                x = next;
                for i in 0..H - 1 {
                    for j in 0..=i {
                        let mut row = [0.; B];
                        for k in 0..H {
                            axpy(&mut row, self.a[j][k], &tmp[i][k]);
                        }
                        p[i][j] = row;
                        p[j][i] = row;
                    }
                    for b in 0..B {
                        p[i][H - 1][b] = rho * tmp[i][H - 1][b];
                    }
                    p[H - 1][i] = p[i][H - 1];
                }
                for v in &mut p[H - 1][H - 1] {
                    *v = 1. + rho * (rho * *v)
                }
                let Some(y) = *obs else { continue };
                let mut v = [[0.; B]; H];
                let mut s = r;
                let mut e = [y; B];
                for i in 0..H {
                    for j in [0, 2, 4] {
                        axpy(&mut v[i], self.l[j], &p[i][j]);
                    }
                }
                // Only first moments and TFP load on output.
                for i in [0, 2, 4] {
                    axpy(&mut s, self.l[i], &v[i]);
                    axpy(&mut e, -self.l[i], &x[i]);
                }
                for b in 0..B {
                    // Accumulate products away from under/overflow. For large
                    // or tiny factors, take their logarithm immediately.
                    if (1e-100..1e100).contains(&s[b]) {
                        product[b] *= s[b];
                        if !(1e-100..1e100).contains(&product[b]) {
                            logdet[b] += product[b].ln();
                            product[b] = 1.;
                        }
                    } else {
                        logdet[b] += s[b].ln();
                    }
                    s[b] = 1. / s[b];
                    ss[b] += e[b] * e[b] * s[b];
                }
                for i in 0..H {
                    let gain: Row = std::array::from_fn(|b| v[i][b] * s[b]);
                    for b in 0..B {
                        x[i][b] += gain[b] * e[b]
                    }
                    for j in 0..=i {
                        for b in 0..B {
                            p[i][j][b] -= gain[b] * v[j][b]
                        }
                        p[j][i] = p[i][j];
                    }
                }
            }
            for (b, est) in results.iter_mut().enumerate() {
                logdet[b] += product[b].ln();
                let variance = ss[b] / n;
                let ll = -0.5 * (n * (1. + (std::f64::consts::TAU * variance).ln()) + logdet[b]);
                if !ll.is_finite() {
                    return Err("degenerate profile likelihood");
                }
                *est = Estimate {
                    sigma: variance.sqrt(),
                    noise: grid[b] * variance.sqrt(),
                    log_likelihood: ll,
                };
            }
        }
        Ok(())
    }
}
#[inline(always)]
fn axpy(y: &mut Row, a: f64, x: &Row) {
    for i in 0..B {
        y[i] += a * x[i]
    }
}
pub fn ratios() -> Vec<f64> {
    (0..512)
        .map(|i| {
            if i == 0 {
                0.
            } else {
                10f64.powf(-3. + 5. * (i - 1) as f64 / 510.)
            }
        })
        .collect()
}
