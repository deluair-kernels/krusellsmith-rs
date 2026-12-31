//! Full-rank OLS inference. Rank-deficient fits report the minimum-norm
//! coefficients and rank, but do not assign SEs to unidentified coefficients.
use crate::Result;
use nalgebra::{DMatrix as Matrix, DVector as Vector};
use std::collections::BTreeMap;

pub enum Se<'a> {
    Classical,
    Hc(u8),
    /// Bartlett weights, no degrees-of-freedom correction. Times strictly increasing.
    Hac(usize, &'a [usize]),
    /// One-way clusters, versions 1, 2 and 3.
    Cluster(u8, &'a [usize]),
    Pairs {
        draws: usize,
        seed: u64,
    },
}
pub struct Regression {
    pub coefficients: Vector<f64>,
    pub residuals: Vector<f64>,
    pub rank: usize,
    x: Matrix<f64>,
    y: Vector<f64>,
    pinv: Matrix<f64>,
    u: Matrix<f64>,
}
impl Regression {
    pub fn fit(x: Matrix<f64>, y: Vector<f64>) -> Result<Self> {
        let (n, k) = x.shape();
        if k == 0 || n < k || n != y.len() || !x.iter().chain(y.iter()).all(|v| v.is_finite()) {
            return Err("invalid regression sample");
        }
        let svd = x
            .clone()
            .try_svd(true, true, 1e-15, 1000)
            .ok_or("SVD failed")?;
        let cutoff = f64::EPSILON * n as f64 * svd.singular_values.max();
        let rank = svd.rank(cutoff);
        let u = svd.u.clone().ok_or("missing singular vectors")?;
        let pinv = svd.pseudo_inverse(cutoff)?;
        let coefficients = &pinv * &y;
        let residuals = &y - &x * &coefficients;
        if !coefficients
            .iter()
            .chain(residuals.iter())
            .all(|v| v.is_finite())
        {
            return Err("nonfinite regression");
        }
        Ok(Self {
            x,
            y,
            pinv,
            u,
            rank,
            coefficients,
            residuals,
        })
    }
    pub fn covariance(&self, method: Se<'_>) -> Result<Matrix<f64>> {
        let (n, k) = self.x.shape();
        if self.rank != k || n <= k {
            return Err("unidentified coefficients or no residual degrees of freedom");
        }
        let mut cov = Matrix::zeros(k, k);
        let df = (n - k) as f64;
        let score = |i| self.pinv.column(i) * self.residuals[i];
        match method {
            Se::Classical => {
                cov = (&self.pinv * self.pinv.transpose()) * (self.residuals.norm_squared() / df)
            }
            Se::Hc(v @ 0..=3) => {
                for i in 0..n {
                    let s = score(i);
                    let d = 1. - self.u.row(i).norm_squared();
                    if v >= 2 && d <= 1e-12 {
                        return Err("unit leverage");
                    }
                    let weight = match v {
                        0 => 1.,
                        1 => n as f64 / df,
                        2 => 1. / d,
                        _ => 1. / (d * d),
                    };
                    cov.ger(weight, &s, &s, 1.);
                }
            }
            Se::Hac(lag, times) => {
                if times.len() != n || times.windows(2).any(|w| w[0] >= w[1]) {
                    return Err("invalid HAC time index");
                }
                for i in 0..n {
                    let s = score(i);
                    cov.ger(1., &s, &s, 1.);
                    for j in (0..i).rev() {
                        let gap = times[i] - times[j];
                        if gap > lag {
                            break;
                        }
                        let w = 1. - gap as f64 / (lag as f64 + 1.);
                        let t = score(j);
                        cov.ger(w, &s, &t, 1.);
                        cov.ger(w, &t, &s, 1.);
                    }
                }
            }
            Se::Cluster(v @ 1..=3, groups) => {
                if groups.len() != n {
                    return Err("wrong cluster count");
                }
                let mut map = BTreeMap::new();
                for (i, &g) in groups.iter().enumerate() {
                    map.entry(g).or_insert_with(Vec::new).push(i)
                }
                let count = map.len() as f64;
                if count < 2. {
                    return Err("too few clusters");
                }
                for indices in map.values() {
                    let mut r = self.residuals.select_rows(indices);
                    if v > 1 {
                        // (I-U_g U_g')^(-a) r via the small k by k Gram matrix.
                        let u = self.u.select_rows(indices);
                        let eig = (&u.transpose() * &u).symmetric_eigen();
                        let mut weights = eig.eigenvalues;
                        for d in weights.iter_mut() {
                            let rest = 1. - *d;
                            if rest <= 1e-12 {
                                return Err("singular cluster leverage");
                            }
                            *d = if v == 2 {
                                1. / (rest.sqrt() * (1. + rest.sqrt()))
                            } else {
                                1. / rest
                            };
                        }
                        let basis = u * eig.eigenvectors;
                        r += &basis * weights.component_mul(&(basis.transpose() * &r));
                    }
                    let s = self.pinv.select_columns(indices) * r;
                    cov.ger(1., &s, &s, 1.);
                }
                cov *= match v {
                    1 => count / (count - 1.) * (n - 1) as f64 / df,
                    2 => 1.,
                    _ => (count - 1.) / count,
                };
            }
            Se::Pairs { draws, seed } if draws >= 2 => {
                let mut rng = crate::simulation::Random(seed);
                let mut mean = Vector::zeros(k);
                for t in 1..=draws {
                    let rows: Vec<_> = (0..n).map(|_| (rng.draw() * n as f64) as usize).collect();
                    let fit = Self::fit(self.x.select_rows(&rows), self.y.select_rows(&rows))?;
                    if fit.rank != k {
                        return Err("rank deficient bootstrap sample");
                    }
                    let delta = fit.coefficients - &mean;
                    mean += &delta / (t as f64);
                    cov.ger((t - 1) as f64 / t as f64, &delta, &delta, 1.);
                }
                cov /= (draws - 1) as f64;
            }
            _ => return Err("invalid covariance option"),
        }
        if cov.iter().any(|v| !v.is_finite()) || cov.diagonal().iter().any(|&v| v < 0.) {
            return Err("invalid covariance");
        }
        Ok(cov)
    }
}
