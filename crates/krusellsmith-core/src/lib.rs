//! Incomplete markets with aggregate productivity risk. Assets vary fastest.
//!
//! Check the end-of-period employment shares and capital implied by the histogram.
//! ```
//! use krusellsmith_core::{Model, Engine, Method};
//! let model = Model::default();
//! let policy = model.solve([[0.05, 0.97]; 2], Method::Egm, 1e-7, 1500)?;
//! let path = policy.simulate(Engine::Histogram, 1000, 42)?;
//! let mass = &path.distribution;
//! let n = model.assets.len();
//! assert!(mass.iter().all(|&p| p >= 0.0));
//! assert!((mass.iter().sum::<f64>() - 1.0).abs() < 1e-12);
//! let u = mass[..n].iter().sum::<f64>();
//! assert!((u - model.unemployment[path.final_regime]).abs() < 1e-12);
//! let k: f64 = model.assets.iter().enumerate().map(|(i,a)| a*(mass[i]+mass[i+n])).sum();
//! assert!((k - path.capital[1000]).abs() < 1e-12);
//! let panel = policy.simulate(Engine::Panel(1000), 1000, 42)?;
//! assert_eq!(path.regimes, panel.regimes);
//! let d = path.diagnose(policy.law, 100)?;
//! let mut log_k = path.capital[100].ln();
//! let mut errors = Vec::new();
//! for t in 100..1000 {
//!     let [a,b] = policy.law[path.regimes[t]];
//!     log_k = a + b*log_k;
//!     errors.push((path.capital[t+1].ln() - log_k).abs());
//! }
//! assert_eq!(d.max_abs_log, errors.into_iter().fold(0.0, f64::max));
//! # Ok::<(), &'static str>(())
//! ```
//!
//! Fit a conditional density to the stationary economy and recover its moments.
//! ```
//! use krusellsmith_core::{Model, perturb::Family};
//! let m = Model::default();
//! let linear = m.perturb(0, 2, 0.9)?;
//! let family = Family::new(&m.assets, 2)?;
//! for target in linear.moments.chunks_exact(2) {
//!     let p = family.project(target)?;
//!     let actual = family.moments(&p)?;
//!     assert!(target.iter().zip(actual).all(|(a,b)| (a-b).abs() < 1e-12));
//! }
//! let shock = linear.step(&[0.0; 5], 0.01)?;
//! assert_eq!(&shock[..4], &[0.0; 4]);
//! let next = linear.step(&shock, 0.0)?;
//! assert!((next[4] - 0.009).abs() < 1e-12);
//! assert!(next[0] > 0.0);
//! // Capital is predetermined. Only measurement noise enters the first observation.
//! let ll = linear.likelihood(&[0.0], 0.01, 0.001)?;
//! assert!((ll + 0.5*(std::f64::consts::TAU*1e-6).ln()).abs() < 1e-12);
//! # Ok::<(), &'static str>(())
//! ```
mod simulation;
pub use simulation::*;
pub mod perturb;

pub type Result<T> = std::result::Result<T, &'static str>;
pub type Law = [[f64; 2]; 2];
#[derive(Clone, Copy, Debug)]
pub enum Method {
    Egm,
    Vfi,
}
#[derive(Clone)]
pub struct Model {
    pub beta: f64,
    pub gamma: f64,
    pub alpha: f64,
    pub delta: f64,
    pub benefit: f64,
    pub productivity: [f64; 2],
    pub unemployment: [f64; 2],
    pub stay: [f64; 2],
    /// Conditional probability of remaining unemployed by current and next regime.
    pub persistence: [[f64; 2]; 2],
    pub assets: Vec<f64>,
    pub capital: Vec<f64>,
}
impl Default for Model {
    fn default() -> Self {
        Self {
            beta: 0.96,
            gamma: 2.,
            alpha: 0.36,
            delta: 0.08,
            benefit: 0.15,
            productivity: [0.98, 1.02],
            unemployment: [0.09, 0.04],
            stay: [0.875; 2],
            persistence: [[0.6, 0.25], [0.75, 0.4]],
            assets: (0..160).map(|i| 40. * (i as f64 / 159.).powi(2)).collect(),
            capital: (0..11).map(|i| 3. + 0.5 * i as f64).collect(),
        }
    }
}
fn unit(x: f64) -> bool {
    x > 0. && x < 1.
}
fn grid(x: &[f64]) -> bool {
    x.len() >= 2 && x[0].is_finite() && x.windows(2).all(|p| p[0] < p[1] && p[1].is_finite())
}
fn bracket(x: &[f64], v: f64) -> (usize, f64) {
    let i = x
        .partition_point(|&a| a <= v)
        .saturating_sub(1)
        .min(x.len() - 2);
    (i, ((v - x[i]) / (x[i + 1] - x[i])).clamp(0., 1.))
}
fn mix(a: f64, b: f64, w: f64) -> f64 {
    a + w * (b - a)
}
fn forecast(law: Law, z: usize, k: f64) -> f64 {
    (law[z][0] + law[z][1] * k.ln()).exp()
}
fn distance(a: &[f64], b: &[f64]) -> Result<f64> {
    a.iter().zip(b).try_fold(0_f64, |d, (x, y)| {
        let v = (x - y).abs();
        if v.is_finite() {
            Ok(d.max(v))
        } else {
            Err("nonfinite iterate")
        }
    })
}
#[derive(Clone)]
pub struct Policy {
    model: Model,
    pub law: Law,
    saving: Vec<f64>,
    pub iterations: usize,
}
impl Policy {
    pub fn savings(&self) -> &[f64] {
        &self.saving
    }
    pub fn model(&self) -> &Model {
        &self.model
    }
}
impl Model {
    fn validate(&self) -> Result<()> {
        if !(unit(self.beta)
            && unit(self.alpha)
            && unit(self.delta)
            && unit(self.benefit)
            && self.gamma > 0.
            && self.gamma.is_finite()
            && grid(&self.assets)
            && self.assets[0] == 0.
            && grid(&self.capital)
            && self.capital[0] > 0.
            && self.capital.last() < self.assets.last()
            && self.stay.iter().chain(&self.unemployment).all(|&x| unit(x))
            && self.productivity.iter().all(|&x| x > 0. && x.is_finite()))
        {
            return Err("invalid preferences, technology or grid");
        }
        for z in 0..2 {
            for q in 0..2 {
                for e in 0..2 {
                    if !(0. ..=1.).contains(&self.job(z, q, e)) || self.prices(z, 1., 1.).1[1] <= 0.
                    {
                        return Err("inconsistent employment or transfers");
                    }
                }
            }
        }
        Ok(())
    }
    pub fn job(&self, z: usize, q: usize, e: usize) -> f64 {
        let u = self.unemployment[z];
        let p = self.persistence[z][q];
        if e == 0 {
            p
        } else {
            (self.unemployment[q] - u * p) / (1. - u)
        }
    }
    fn prices(&self, z: usize, k: f64, a: f64) -> (f64, [f64; 2]) {
        let l = 1. - self.unemployment[z];
        let x = k / l;
        let w = (1. - self.alpha) * a * x.powf(self.alpha);
        (
            1. - self.delta + self.alpha * a * x.powf(self.alpha - 1.),
            [w * self.benefit, w * (1. - self.benefit * (1. - l) / l)],
        )
    }
    fn utility(&self, c: f64) -> f64 {
        if self.gamma == 1. {
            c.ln()
        } else if self.gamma == 2. {
            -1. / c
        } else {
            c.powf(1. - self.gamma) / (1. - self.gamma)
        }
    }
    pub fn solve(&self, law: Law, method: Method, tolerance: f64, limit: usize) -> Result<Policy> {
        self.validate()?;
        let a = &self.assets;
        let n = a.len();
        let m = self.capital.len();
        let size = 4 * m * n;
        let mut old = vec![0.; size];
        let mut next = old.clone();
        let mut saving = old.clone();
        let mut ev = vec![0.; n];
        let mut endogenous = ev.clone();
        if !(tolerance > 0. && tolerance.is_finite()) {
            return Err("invalid tolerance");
        }
        for iteration in 1..=limit {
            for z in 0..2 {
                for (j, &k) in self.capital.iter().enumerate() {
                    let kp = forecast(law, z, k);
                    if !(self.capital[0]..=self.capital[m - 1]).contains(&kp) {
                        return Err("forecast outside capital grid");
                    }
                    let (h, w) = bracket(&self.capital, kp);
                    let (r, y) = self.prices(z, k, self.productivity[z]);
                    for (e, &current_income) in y.iter().enumerate() {
                        let base = ((z * m + j) * 2 + e) * n;
                        ev.fill(0.);
                        for q in 0..2 {
                            let (rp, yp) = self.prices(q, kp, self.productivity[q]);
                            let prob = if z == q {
                                self.stay[z]
                            } else {
                                1. - self.stay[z]
                            };
                            for (f, income) in yp.into_iter().enumerate() {
                                let p = self.job(z, q, e);
                                let weight = self.beta * prob * if f == 0 { p } else { 1. - p };
                                let b = ((q * m + h) * 2 + f) * n;
                                for i in 0..n {
                                    let v = mix(old[b + i], old[b + 2 * n + i], w);
                                    ev[i] += weight
                                        * match method {
                                            Method::Egm => {
                                                let c = rp * a[i] + income - v;
                                                if c <= 0. {
                                                    return Err("infeasible consumption");
                                                }
                                                if self.gamma == 2. {
                                                    rp / (c * c)
                                                } else {
                                                    rp * c.powf(-self.gamma)
                                                }
                                            }
                                            Method::Vfi => v,
                                        };
                                }
                            }
                        }
                        match method {
                            Method::Egm => {
                                invert(
                                    a,
                                    &ev,
                                    r,
                                    current_income,
                                    self.gamma,
                                    &mut endogenous,
                                    &mut next[base..base + n],
                                )?;
                            }
                            Method::Vfi => {
                                // Increasing differences in cash and savings imply
                                // monotone argmax, even off a concave continuation.
                                let mut lower = 0;
                                for i in 0..n {
                                    let cash = r * a[i] + current_income;
                                    let mut best = f64::NEG_INFINITY;
                                    let start = lower;
                                    for l in start..n {
                                        if a[l] >= cash {
                                            break;
                                        }
                                        let v = self.utility(cash - a[l]) + ev[l];
                                        if v > best {
                                            best = v;
                                            lower = l;
                                            saving[base + i] = a[l]
                                        }
                                    }
                                    next[base + i] = best;
                                }
                            }
                        }
                    }
                }
            }
            let d = distance(&old, &next)?;
            std::mem::swap(&mut old, &mut next);
            if d < tolerance {
                return Ok(Policy {
                    model: self.clone(),
                    law,
                    saving: match method {
                        Method::Egm => old,
                        Method::Vfi => saving,
                    },
                    iterations: iteration,
                });
            }
        }
        Err("household iteration limit")
    }
}
fn invert(
    a: &[f64],
    ev: &[f64],
    r: f64,
    y: f64,
    gamma: f64,
    x: &mut [f64],
    out: &mut [f64],
) -> Result<()> {
    for i in 0..a.len() {
        if !ev[i].is_finite() || ev[i] <= 0. {
            return Err("invalid marginal utility");
        }
        let c = if gamma == 2. {
            1. / ev[i].sqrt()
        } else {
            ev[i].powf(-1. / gamma)
        };
        x[i] = (a[i] + c - y) / r;
    }
    if !grid(x) {
        return Err("nonmonotone endogenous grid");
    }
    let mut j = 0;
    for (i, &v) in a.iter().enumerate() {
        while j + 2 < a.len() && x[j + 1] < v {
            j += 1
        }
        out[i] = mix(
            a[j],
            a[j + 1],
            ((v - x[j]) / (x[j + 1] - x[j])).clamp(0., 1.),
        );
    }
    Ok(())
}

pub mod empirical;
pub mod inference;
pub mod profile;

#[derive(Debug)]
pub struct EulerErrors {
    pub max_relative: f64,
    pub rms_relative: f64,
    pub floor_nodes: usize,
    pub ceiling_nodes: usize,
}
impl Policy {
    /// Consumption-equivalent Euler errors on all policy nodes, one-sided at constraints.
    pub fn euler_errors(&self) -> Result<EulerErrors> {
        let m = &self.model;
        let n = m.assets.len();
        let mut current = vec![0.; 2 * n];
        let mut future = [current.clone(), current.clone()];
        let mut report = EulerErrors {
            max_relative: 0.,
            rms_relative: 0.,
            floor_nodes: 0,
            ceiling_nodes: 0,
        };
        for z in 0..2 {
            for &k in &m.capital {
                self.at(z, k, &mut current)?;
                let kp = forecast(self.law, z, k);
                let (r, y) = m.prices(z, k, m.productivity[z]);
                for (q, g) in future.iter_mut().enumerate() {
                    self.at(q, kp, g)?
                }
                for (i, &choice) in current.iter().enumerate() {
                    let e = i / n;
                    let c = r * m.assets[i % n] + y[e] - choice;
                    let (j, w) = bracket(&m.assets, choice);
                    let mut mu = 0.;
                    for (q, g) in future.iter().enumerate() {
                        let (rp, yp) = m.prices(q, kp, m.productivity[q]);
                        let prob = if q == z { m.stay[z] } else { 1. - m.stay[z] };
                        let p = m.job(z, q, e);
                        for (f, income) in yp.iter().enumerate() {
                            let b = f * n + j;
                            let cp = rp * choice + income - mix(g[b], g[b + 1], w);
                            if cp <= 0. {
                                return Err("nonpositive future consumption");
                            }
                            mu += prob * (if f == 0 { p } else { 1. - p }) * rp * cp.powf(-m.gamma);
                        }
                    }
                    let d = 1. - (m.beta * mu).powf(-1. / m.gamma) / c;
                    if c <= 0. || !d.is_finite() {
                        return Err("invalid Euler residual");
                    }
                    let err = if choice == 0. {
                        report.floor_nodes += 1;
                        d.max(0.)
                    } else if choice == m.assets[n - 1] {
                        report.ceiling_nodes += 1;
                        (-d).max(0.)
                    } else {
                        d.abs()
                    };
                    report.max_relative = report.max_relative.max(err);
                    report.rms_relative += err * err;
                }
            }
        }
        report.rms_relative = (report.rms_relative / self.saving.len() as f64).sqrt();
        Ok(report)
    }
}
