use super::*;
#[derive(Clone, Copy)]
pub enum Engine {
    Histogram,
    Panel(usize),
}
#[derive(Clone, Copy)]
pub struct Config {
    pub periods: usize,
    pub burn: usize,
    pub seed: u64,
    pub engine: Engine,
    pub method: Method,
    pub damping: f64,
    pub tolerance: f64,
    pub limit: usize,
    pub household_tol: f64,
    pub household_limit: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            periods: 10000,
            burn: 1000,
            seed: 42,
            engine: Engine::Histogram,
            method: Method::Egm,
            damping: 0.6,
            tolerance: 1e-5,
            limit: 80,
            household_tol: 1e-7,
            household_limit: 1500,
        }
    }
}
pub struct Path {
    pub capital: Vec<f64>,
    pub regimes: Vec<usize>,
    pub distribution: Vec<f64>,
    pub final_regime: usize,
}
#[derive(Debug)]
pub struct Diagnostics {
    pub fitted: Law,
    pub r2: [f64; 2],
    pub mean_abs_log: f64,
    pub max_abs_log: f64,
    pub rms_one_step: f64,
}
pub struct Equilibrium {
    pub policy: Policy,
    pub path: Path,
    pub diagnostics: Diagnostics,
    pub iterations: usize,
    pub residual: f64,
}
pub(crate) struct Random(pub(crate) u64);
impl Random {
    pub(crate) fn draw(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }
}
/// Add a single origin employment block to two destination blocks.
/// The caller clears destinations once per period, before processing both origins.
pub fn scatter(
    mass: &[f64],
    index: &[usize],
    weight: &[f64],
    p: f64,
    u: &mut [f64],
    e: &mut [f64],
) {
    assert_eq!(mass.len(), index.len());
    assert_eq!(mass.len(), weight.len());
    for ((&m, &j), &w) in mass.iter().zip(index).zip(weight) {
        let b = m * w;
        let a = m - b;
        u[j] += p * a;
        u[j + 1] += p * b;
        e[j] += (1. - p) * a;
        e[j + 1] += (1. - p) * b;
    }
}
pub(super) fn transport(
    model: &Model,
    g: &[f64],
    mass: &[f64],
    (z, q): (usize, usize),
    out: &mut [f64],
    ix: &mut [usize],
    w: &mut [f64],
) {
    let n = model.assets.len();
    out.fill(0.);
    let (u, e) = out.split_at_mut(n);
    for s in 0..2 {
        let b = s * n;
        for i in 0..n {
            (ix[i], w[i]) = bracket(&model.assets, g[b + i])
        }
        scatter(&mass[b..b + n], ix, w, model.job(z, q, s), u, e);
    }
}
impl Policy {
    pub fn at(&self, z: usize, k: f64, out: &mut [f64]) -> Result<()> {
        let x = &self.model.capital;
        let len = 2 * self.model.assets.len();
        if z >= 2 || out.len() != len || !(x[0]..=x[x.len() - 1]).contains(&k) {
            return Err("invalid regime, buffer or simulated capital outside grid");
        }
        let (j, w) = bracket(x, k);
        let b = (z * x.len() + j) * len;
        for (i, v) in out.iter_mut().enumerate() {
            *v = mix(self.saving[b + i], self.saving[b + len + i], w)
        }
        Ok(())
    }
    pub fn simulate(&self, engine: Engine, periods: usize, seed: u64) -> Result<Path> {
        let m = &self.model;
        let a = &m.assets;
        let n = a.len();
        let mut rng = Random(seed);
        let mut panel = Random(!seed);
        let mut k = m.capital[m.capital.len() / 2];
        let mut z = 0;
        if periods >= (isize::MAX as usize) / 8
            || matches!(engine,Engine::Panel(c) if c>isize::MAX as usize/8)
        {
            return Err("simulation too large");
        }
        let mut capital = Vec::with_capacity(periods + 1);
        capital.push(k);
        let mut regimes = Vec::with_capacity(periods);
        let mut mass = vec![0.; 2 * n];
        let mut out = mass.clone();
        let mut g = mass.clone();
        let mut ix = vec![0; n];
        let mut w = vec![0.; n];
        let (i, f) = bracket(a, k);
        for s in 0..2 {
            let p = if s == 0 {
                m.unemployment[z]
            } else {
                1. - m.unemployment[z]
            };
            mass[s * n + i] = p * (1. - f);
            mass[s * n + i + 1] = p * f;
        }
        let count = match engine {
            Engine::Panel(0) => return Err("empty panel"),
            Engine::Panel(c) => c,
            _ => 0,
        };
        let mut agents = vec![k; count];
        let mut cells = vec![i; count];
        let mut jobs: Vec<_> = (0..count)
            .map(|_| usize::from(panel.draw() >= m.unemployment[z]))
            .collect();
        for _ in 0..periods {
            self.at(z, k, &mut g)?;
            regimes.push(z);
            let q = if rng.draw() < m.stay[z] { z } else { 1 - z };
            if count == 0 {
                transport(m, &g, &mass, (z, q), &mut out, &mut ix, &mut w);
                std::mem::swap(&mut mass, &mut out);
                k = (0..n).map(|i| a[i] * (mass[i] + mass[i + n])).sum();
            } else {
                let probs = [m.job(z, q, 0), m.job(z, q, 1)];
                let mut sum = 0.;
                for ((v, s), cell) in agents.iter_mut().zip(&mut jobs).zip(&mut cells) {
                    // Savings usually move only one or two cells per quarter.
                    let mut j = *cell;
                    while j > 0 && *v < a[j] {
                        j -= 1
                    }
                    while j + 2 < n && *v >= a[j + 1] {
                        j += 1
                    }
                    *cell = j;
                    let b = *s * n + j;
                    *v = mix(
                        g[b],
                        g[b + 1],
                        ((*v - a[j]) / (a[j + 1] - a[j])).clamp(0., 1.),
                    );
                    sum += *v;
                    *s = usize::from(panel.draw() >= probs[*s]);
                }
                k = sum / count as f64;
            }
            capital.push(k);
            z = q;
        }
        if count > 0 {
            mass.fill(0.);
            for (v, s) in agents.into_iter().zip(jobs) {
                let (i, f) = bracket(a, v);
                mass[s * n + i] += (1. - f) / count as f64;
                mass[s * n + i + 1] += f / count as f64;
            }
        }
        Ok(Path {
            capital,
            regimes,
            distribution: mass,
            final_regime: z,
        })
    }
}
impl Path {
    pub fn diagnose(&self, law: Law, burn: usize) -> Result<Diagnostics> {
        let t = self.regimes.len();
        if burn >= t || self.capital.len() != t + 1 {
            return Err("invalid path or burn");
        }
        let mut fit = [[0.; 2]; 2];
        let mut r2 = [0.; 2];
        let mut stats = [[0.; 6]; 2];
        let mut pred = self.capital[burn].ln();
        let mut sum = 0.;
        let mut max = 0_f64;
        let mut sq = 0.;
        for i in burn..t {
            let z = self.regimes[i];
            if z > 1 {
                return Err("unknown regime");
            }
            let x = self.capital[i].ln();
            let y = self.capital[i + 1].ln();
            let s = &mut stats[z];
            s[0] += 1.;
            let dx = x - s[1];
            let dy = y - s[2];
            s[1] += dx / s[0];
            s[2] += dy / s[0];
            s[3] += dx * (x - s[1]);
            s[4] += dx * (y - s[2]);
            s[5] += dy * (y - s[2]);
            pred = law[z][0] + law[z][1] * pred;
            let d = (y - pred).abs();
            sum += d;
            max = max.max(d);
            sq += (y - law[z][0] - law[z][1] * x).powi(2);
        }
        if !sum.is_finite() || !sq.is_finite() {
            return Err("invalid forecast");
        }
        for z in 0..2 {
            let s = stats[z];
            if s[3] <= 1e-16 || s[5] <= 1e-16 {
                return Err("insufficient variation by regime");
            }
            let b = s[4] / s[3];
            fit[z] = [s[2] - b * s[1], b];
            r2[z] = s[4].powi(2) / (s[3] * s[5]);
        }
        let n = (t - burn) as f64;
        Ok(Diagnostics {
            fitted: fit,
            r2,
            mean_abs_log: sum / n,
            max_abs_log: max,
            rms_one_step: (sq / n).sqrt(),
        })
    }
}
impl Model {
    pub fn equilibrium(&self, mut law: Law, c: Config) -> Result<Equilibrium> {
        if !(c.damping > 0.
            && c.damping <= 1.
            && c.tolerance > 0.
            && c.tolerance.is_finite()
            && c.burn < c.periods)
        {
            return Err("invalid iteration settings");
        }
        for iterations in 1..=c.limit {
            let policy = self.solve(law, c.method, c.household_tol, c.household_limit)?;
            let path = policy.simulate(c.engine, c.periods, c.seed)?;
            let diagnostics = path.diagnose(law, c.burn)?;
            let residual = distance(law.as_flattened(), diagnostics.fitted.as_flattened())?;
            if residual < c.tolerance {
                return Ok(Equilibrium {
                    policy,
                    path,
                    diagnostics,
                    iterations,
                    residual,
                });
            }
            for (v, target) in law
                .as_flattened_mut()
                .iter_mut()
                .zip(diagnostics.fitted.as_flattened())
            {
                *v = mix(*v, *target, c.damping);
            }
        }
        Err("aggregate iteration limit")
    }
}

impl Path {
    /// SVD refit of the regime-specific law, retaining the actual dates for HAC.
    /// The inner iteration uses online centered moments to avoid allocating X.
    pub fn regression(
        &self,
        regime: usize,
        burn: usize,
    ) -> Result<(crate::inference::Regression, Vec<usize>)> {
        use nalgebra::{DMatrix, DVector};
        if regime >= 2
            || self.regimes.len() + 1 != self.capital.len()
            || burn >= self.regimes.len()
            || self.regimes[burn..].iter().any(|&z| z >= 2)
        {
            return Err("invalid path or regime");
        }
        let t: Vec<_> = (burn..self.regimes.len())
            .filter(|&i| self.regimes[i] == regime)
            .collect();
        let x = DMatrix::from_fn(t.len(), 2, |i, j| {
            if j == 0 {
                1.
            } else {
                self.capital[t[i]].ln()
            }
        });
        let y = DVector::from_iterator(t.len(), t.iter().map(|&i| self.capital[i + 1].ln()));
        Ok((crate::inference::Regression::fit(x, y)?, t))
    }
}
