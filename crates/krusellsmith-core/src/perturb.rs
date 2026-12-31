//! Discrete exponential-family closure and first-order rational expectations.
use super::*;
#[derive(Clone)]
pub struct Family {
    basis: Vec<Vec<f64>>,
}
fn solve_linear(mut a: Vec<f64>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    // Equilibrate to a correlation matrix before pivoting.
    let scale: Vec<_> = (0..n).map(|i| a[i * n + i].sqrt()).collect();
    if scale.iter().any(|v| *v == 0. || !v.is_finite()) {
        return Err("degenerate moment basis");
    }
    for i in 0..n {
        b[i] /= scale[i];
        for j in 0..n {
            a[i * n + j] /= scale[i] * scale[j];
        }
    }
    for i in 0..n {
        let mut p = i;
        for j in i + 1..n {
            if a[j * n + i].abs() > a[p * n + i].abs() {
                p = j
            }
        }
        if a[p * n + i].abs() < 1e-14 {
            return Err("singular moment covariance");
        }
        for k in i..n {
            a.swap(i * n + k, p * n + k)
        }
        b.swap(i, p);
        for j in i + 1..n {
            let f = a[j * n + i] / a[i * n + i];
            for k in i..n {
                a[j * n + k] -= f * a[i * n + k]
            }
            b[j] -= f * b[i];
        }
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            b[i] -= a[i * n + j] * b[j]
        }
        b[i] /= a[i * n + i]
    }
    for (v, s) in b.iter_mut().zip(scale) {
        *v /= s;
    }
    Ok(b)
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
impl Family {
    pub fn new(a: &[f64], order: usize) -> Result<Self> {
        if !grid(a) || a[0] != 0. || !(1..=6).contains(&order) || order >= a.len() {
            return Err("invalid moment basis");
        }
        let scale = a[a.len() - 1];
        Ok(Self {
            basis: (1..=order)
                .map(|j| a.iter().map(|x| (x / scale).powi(j as i32)).collect())
                .collect(),
        })
    }
    pub fn moments(&self, p: &[f64]) -> Result<Vec<f64>> {
        if p.len() != self.basis[0].len()
            || p.iter().any(|&x| x < 0.)
            || (p.iter().sum::<f64>() - 1.).abs() > 1e-8
        {
            return Err("invalid distribution");
        }
        let m: Vec<_> = self.basis.iter().map(|b| dot(b, p)).collect();
        distance(&m, &m)?;
        Ok(m)
    }
    fn density(&self, theta: &[f64]) -> (Vec<f64>, f64) {
        let mut p = vec![0.; self.basis[0].len()];
        for (b, v) in self.basis.iter().zip(theta) {
            for (x, t) in p.iter_mut().zip(b) {
                *x += v * t
            }
        }
        let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for x in &mut p {
            *x = (*x - max).exp()
        }
        let sum = p.iter().sum::<f64>();
        for x in &mut p {
            *x /= sum
        }
        (p, max + sum.ln())
    }
    fn covariance(&self, p: &[f64], m: &[f64]) -> Vec<f64> {
        let mut c = Vec::new();
        for (i, x) in self.basis.iter().enumerate() {
            for (j, y) in self.basis.iter().enumerate() {
                c.push(
                    (0..p.len())
                        .map(|k| p[k] * (x[k] - m[i]) * (y[k] - m[j]))
                        .sum(),
                )
            }
        }
        c
    }
    pub fn project(&self, target: &[f64]) -> Result<Vec<f64>> {
        let mut theta = vec![0.; self.basis.len()];
        if target.len() != theta.len() {
            return Err("wrong moment count");
        }
        let (mut p, log_z) = self.density(&theta);
        let mut dual = log_z - dot(&theta, target);
        for _ in 0..100 {
            let m = self.moments(&p)?;
            let d = distance(&m, target)?;
            if d < 1e-12 {
                return Ok(p);
            }
            let step = solve_linear(
                self.covariance(&p, &m),
                target.iter().zip(&m).map(|(x, y)| x - y).collect(),
            )?;
            let slope: f64 = m
                .iter()
                .zip(target)
                .zip(&step)
                .map(|((x, y), v)| (x - y) * v)
                .sum();
            let mut rate = 1.;
            loop {
                let trial: Vec<_> = theta.iter().zip(&step).map(|(x, s)| x + rate * s).collect();
                let (q, z) = self.density(&trial);
                let value = z - dot(&trial, target);
                // At roundoff in the dual, compare the gradient directly.
                if (rate * slope < -1e-12 && value <= dual + 1e-4 * rate * slope)
                    || (rate * slope >= -1e-12 && distance(&self.moments(&q)?, target)? < d)
                {
                    dual = value;
                    theta = trial;
                    p = q;
                    break;
                }
                rate *= 0.5;
                if rate < 1e-12 {
                    return Err("moment projection stalled");
                }
            }
        }
        Err("moment iteration limit")
    }
}
pub struct Linear {
    pub capital: f64,
    pub savings: Vec<f64>,
    pub distribution: Vec<f64>,
    pub moments: Vec<f64>,
    /// Column-major. Last state is log productivity.
    pub transition: Vec<f64>,
    pub response: Vec<f64>,
    pub residual: f64,
    observation: Vec<f64>,
    alpha: f64,
}
struct Workspace {
    ix: Vec<usize>,
    weights: Vec<f64>,
    mass: Vec<f64>,
    ev: Vec<f64>,
    grid: Vec<f64>,
}
struct System<'a> {
    m: &'a Model,
    f: Family,
    z: usize,
    d: usize,
    shares: [f64; 2],
}
impl System<'_> {
    fn capital(&self, x: &[f64]) -> f64 {
        self.m.assets.last().unwrap() * (self.shares[0] * x[0] + self.shares[1] * x[self.d])
    }
    fn distribution(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut p = Vec::new();
        for s in 0..2 {
            for v in self.f.project(&x[s * self.d..(s + 1) * self.d])? {
                p.push(self.shares[s] * v)
            }
        }
        Ok(p)
    }
    fn advance(&self, p: &[f64], g: &[f64], shock: f64, x: &mut [f64], work: &mut Workspace) {
        let n = p.len() / 2;
        transport(
            self.m,
            g,
            p,
            (self.z, self.z),
            &mut work.mass,
            &mut work.ix,
            &mut work.weights,
        );
        for s in 0..2 {
            let block = &work.mass[s * n..(s + 1) * n];
            for (j, b) in self.f.basis.iter().enumerate() {
                x[s * self.d + j] = dot(block, b) / self.shares[s];
            }
        }
        x[2 * self.d] = shock;
    }
    fn household(
        &self,
        x: &[f64],
        xp: &[f64],
        future: &[f64],
        g: &mut [f64],
        work: &mut Workspace,
    ) -> Result<()> {
        let m = self.m;
        let a = &m.assets;
        let n = a.len();
        let z = self.z;
        let prices =
            |v: &[f64]| m.prices(z, self.capital(v), m.productivity[z] * v[2 * self.d].exp());
        let (r, y) = prices(x);
        let (rp, yp) = prices(xp);
        let ev = &mut work.ev;
        for (e, &income) in y.iter().enumerate() {
            let p = m.job(z, z, e);
            for i in 0..n {
                let c = rp * a[i] + yp[0] - future[i];
                let b = rp * a[i] + yp[1] - future[n + i];
                if c <= 0. || b <= 0. {
                    return Err("perturbation exceeds feasible neighborhood");
                }
                ev[i] = m.beta * rp * (p * c.powf(-m.gamma) + (1. - p) * b.powf(-m.gamma));
            }
            invert(
                a,
                ev,
                r,
                income,
                m.gamma,
                &mut work.grid,
                &mut g[e * n..(e + 1) * n],
            )?;
        }
        Ok(())
    }
}
impl Model {
    /// Hold the regime's employment chain fixed and add AR(1) log TFP risk.
    pub fn perturb(&self, z: usize, order: usize, rho: f64) -> Result<Linear> {
        self.validate()?;
        if z > 1 || rho.abs() >= 1. || !rho.is_finite() {
            return Err("invalid regime or persistence");
        }
        let u = self.unemployment[z];
        let f = Family::new(&self.assets, order)?;
        let sys = System {
            m: self,
            z,
            d: order,
            f,
            shares: [u, 1. - u],
        };
        let n = self.assets.len();
        let b = 2 * n;
        let h = 2 * order + 1;
        let mut theta = vec![0.; order];
        theta[0] = -4.;
        let mut x = sys.f.moments(&sys.f.density(&theta).0)?.repeat(2);
        x.push(0.);
        let mut g: Vec<_> = self
            .assets
            .iter()
            .map(|v| 0.9 * v)
            .collect::<Vec<_>>()
            .repeat(2);
        let mut work = Workspace {
            ix: vec![0; n],
            weights: vec![0.; n],
            mass: vec![0.; b],
            ev: vec![0.; n],
            grid: vec![0.; n],
        };
        let mut next = g.clone();
        let mut xp = x.clone();
        let mut err = 1.;
        for _ in 0..5000 {
            let p = sys.distribution(&x)?;
            sys.household(&x, &x, &g, &mut next, &mut work)?;
            sys.advance(&p, &next, 0., &mut xp, &mut work);
            err = distance(&g, &next)?.max(distance(&x, &xp)?);
            if err < 1e-11 {
                break;
            }
            for i in 0..h {
                x[i] = mix(x[i], xp[i], 0.5)
            }
            std::mem::swap(&mut g, &mut next);
        }
        if err >= 1e-11 {
            return Err("stationary closure failed");
        }
        let p = sys.distribution(&x)?;
        let mut response = vec![0.; b * h];
        let mut transition = vec![0.; h * h];
        let mut update = response.clone();
        // Differentiate transport along each policy direction. The next-period
        // household perturbation is G times the resulting state direction H_j.
        let eps = 1e-7;
        let mut directions = Vec::new();
        for j in 0..h {
            let mut plus = x.clone();
            let mut minus = x.clone();
            plus[j] += eps;
            minus[j] -= eps;
            // Differentiate moment matching analytically. A finite change in
            // one high-order moment can leave the feasible moment cone.
            let mut pu = p.clone();
            let mut pd = p.clone();
            if j < 2 * order {
                let s = j / order;
                let offset = s * n;
                let mean = &x[s * order..(s + 1) * order];
                let conditional: Vec<_> = p[offset..offset + n]
                    .iter()
                    .map(|v| v / sys.shares[s])
                    .collect();
                let mut unit = vec![0.; order];
                unit[j % order] = 1.;
                let dt = solve_linear(sys.f.covariance(&conditional, mean), unit)?;
                for i in 0..n {
                    let score: f64 = (0..order)
                        .map(|k| dt[k] * (sys.f.basis[k][i] - mean[k]))
                        .sum();
                    let change = eps * p[offset + i] * score;
                    pu[offset + i] += change;
                    pd[offset + i] -= change;
                }
            }
            directions.push((pu, pd, plus, minus));
        }
        let mut up = g.clone();
        let mut down = g.clone();
        let mut gu = g.clone();
        let mut gd = g.clone();
        let mut yu = x.clone();
        let mut yd = x.clone();
        for _ in 0..2000 {
            for (j, (pu, pd, xu, xd)) in directions.iter().enumerate() {
                up.copy_from_slice(&g);
                down.copy_from_slice(&g);
                for i in 0..b {
                    let change = eps * response[j * b + i];
                    up[i] += change;
                    down[i] -= change;
                }
                sys.advance(pu, &up, rho * xu[h - 1], &mut yu, &mut work);
                sys.advance(pd, &down, rho * xd[h - 1], &mut yd, &mut work);
                for i in 0..h {
                    transition[j * h + i] = (yu[i] - yd[i]) / (2. * eps)
                }
                up.copy_from_slice(&g);
                down.copy_from_slice(&g);
                for k in 0..h {
                    for i in 0..b {
                        up[i] += response[k * b + i] * (yu[k] - x[k]);
                        down[i] += response[k * b + i] * (yd[k] - x[k]);
                    }
                }
                sys.household(xu, &yu, &up, &mut gu, &mut work)?;
                sys.household(xd, &yd, &down, &mut gd, &mut work)?;
                for i in 0..b {
                    update[j * b + i] = (gu[i] - gd[i]) / (2. * eps)
                }
            }
            err = distance(&update, &response)?;
            if err < 2e-6 {
                let mut observation = vec![0.; h];
                for s in 0..2 {
                    observation[s * order] = sys.shares[s] * self.assets[n - 1] / sys.capital(&x)
                }
                return Ok(Linear {
                    capital: sys.capital(&x),
                    savings: g,
                    distribution: p,
                    moments: x[..h - 1].to_vec(),
                    transition,
                    response,
                    residual: err,
                    observation,
                    alpha: self.alpha,
                });
            }
            for i in 0..response.len() {
                response[i] = mix(response[i], update[i], 0.7)
            }
        }
        Err("linear policy iteration failed")
    }
}
impl Linear {
    pub fn step(&self, x: &[f64], innovation: f64) -> Result<Vec<f64>> {
        let h = self.observation.len();
        if x.len() != h || self.transition.len() != h * h {
            return Err("wrong state dimension");
        }
        let mut y = vec![0.; h];
        for (col, &v) in self.transition.chunks_exact(h).zip(x) {
            for (yi, t) in y.iter_mut().zip(col) {
                *yi += t * v
            }
        }
        y[h - 1] += innovation;
        distance(&y, &y)?;
        Ok(y)
    }
    /// Gaussian conditional likelihood of log capital deviations, starting at steady state.
    pub fn likelihood(&self, data: &[f64], sigma: f64, noise: f64) -> Result<f64> {
        if !(sigma > 0. && noise > 0. && sigma.is_finite() && noise.is_finite()) || data.is_empty()
        {
            return Err("invalid likelihood inputs");
        }
        self.filter(
            data.iter().copied().map(Some),
            sigma,
            noise,
            &self.observation,
        )
    }
    /// Log Y = log A + alpha log K + constant for fixed labor.
    pub fn output_loading(&self) -> Vec<f64> {
        let mut l = self.observation.clone();
        for v in &mut l {
            *v *= self.alpha
        }
        *l.last_mut().unwrap() = 1.;
        l
    }
    pub fn output_likelihood(&self, data: &[Option<f64>], sigma: f64, noise: f64) -> Result<f64> {
        self.filter(data.iter().copied(), sigma, noise, &self.output_loading())
    }
    fn filter(
        &self,
        data: impl Iterator<Item = Option<f64>>,
        sigma: f64,
        noise: f64,
        l: &[f64],
    ) -> Result<f64> {
        if !(sigma > 0.
            && noise >= 0.
            && (sigma * sigma + noise * noise).is_finite()
            && sigma * sigma > 0.)
            || self.transition.len() != l.len() * l.len()
        {
            return Err("invalid filter");
        }
        let mut observed = false;
        let h = l.len();
        let mut x = vec![0.; h];
        let mut p = vec![0.; h * h];
        let mut ll = 0.;
        let a = &self.transition;
        let mut tmp = p.clone();
        let mut v = x.clone();
        let mut next = x.clone();
        for obs in data {
            next.fill(0.);
            for (col, &value) in a.chunks_exact(h).zip(&x) {
                for (yi, t) in next.iter_mut().zip(col) {
                    *yi += t * value
                }
            }
            std::mem::swap(&mut x, &mut next);
            for i in 0..h {
                for j in 0..h {
                    tmp[i * h + j] = (0..h).map(|k| a[k * h + i] * p[k * h + j]).sum()
                }
            }
            for i in 0..h {
                for j in 0..h {
                    p[i * h + j] = (0..h).map(|k| tmp[i * h + k] * a[k * h + j]).sum()
                }
            }
            p[h * h - 1] += sigma * sigma;
            let Some(obs) = obs else { continue };
            observed = true;
            for i in 0..h {
                v[i] = dot(&p[i * h..(i + 1) * h], l)
            }
            let s = dot(&v, l) + noise * noise;
            if !s.is_finite() || s <= 0. {
                return Err("invalid innovation variance");
            }
            let e = obs - dot(&x, l);
            ll -= 0.5 * ((std::f64::consts::TAU * s).ln() + e * e / s);
            for i in 0..h {
                x[i] += v[i] * e / s;
                for j in 0..h {
                    p[i * h + j] -= v[i] * v[j] / s
                }
            }
        }
        if observed && ll.is_finite() {
            Ok(ll)
        } else {
            Err("nonfinite likelihood")
        }
    }
}
