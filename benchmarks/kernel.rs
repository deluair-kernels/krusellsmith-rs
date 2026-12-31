use krusellsmith_core::*;
use std::io::{BufWriter, Write};
use std::time::Instant;
const N: usize = 160;
const T: usize = 10000;
struct Block {
    p: f64,
    index: [usize; N],
    weight: [f64; N],
}
fn main() {
    if let Some(file) = std::env::args().nth(2) {
        return profile_run(file);
    }
    let m = Model::default();
    let eq = m.equilibrium([[0.05, 0.97]; 2], Config::default()).unwrap();
    let path = eq.path;
    let init = eq
        .policy
        .simulate(Engine::Histogram, 0, 42)
        .unwrap()
        .distribution;
    let mut file = BufWriter::new(std::fs::File::create(std::env::args().nth(1).unwrap()).unwrap());
    for &v in &init {
        file.write_all(&v.to_le_bytes()).unwrap()
    }
    let mut blocks = Vec::with_capacity(2 * T);
    let mut g = [0.; 2 * N];
    for t in 0..T {
        let z = path.regimes[t];
        let q = path
            .regimes
            .get(t + 1)
            .copied()
            .unwrap_or(path.final_regime);
        eq.policy.at(z, path.capital[t], &mut g).unwrap();
        for s in 0..2 {
            let mut block = Block {
                p: m.job(z, q, s),
                index: [0; N],
                weight: [0.; N],
            };
            file.write_all(&block.p.to_le_bytes()).unwrap();
            for i in 0..N {
                let v = g[s * N + i];
                let j = m
                    .assets
                    .partition_point(|&x| x <= v)
                    .saturating_sub(1)
                    .min(N - 2);
                block.index[i] = j;
                block.weight[i] = (v - m.assets[j]) / (m.assets[j + 1] - m.assets[j]);
                file.write_all(&(j as u64).to_le_bytes()).unwrap();
            }
            for &v in &block.weight {
                file.write_all(&v.to_le_bytes()).unwrap()
            }
            blocks.push(block);
        }
    }
    file.flush().unwrap();
    let mut a = init.clone();
    let mut b = a.clone();
    for _ in 0..10 {
        a.copy_from_slice(&init);
        let start = Instant::now();
        for pair in blocks.as_chunks::<2>().0 {
            b.fill(0.);
            let (u, e) = b.split_at_mut(N);
            for (src, bl) in a.as_chunks::<N>().0.iter().zip(pair) {
                scatter(src, &bl.index, &bl.weight, bl.p, u, e)
            }
            std::mem::swap(&mut a, &mut b);
        }
        let elapsed = start.elapsed().as_nanos();
        assert_eq!(a, path.distribution);
        println!("{elapsed} {a:?}");
    }
}

fn profile_run(file: String) {
    let serial = std::env::args().nth(3).is_some();
    let data = empirical::series(file, "GDPC1").unwrap();
    let trend = empirical::log_trend(&data).unwrap();
    let model = Model::default().perturb(0, 2, 0.9).unwrap();
    let filter = profile::OutputFilter::new(&model).unwrap();
    let grid = profile::ratios();
    let mut scores = vec![profile::Estimate::default(); grid.len()];
    let mut file = BufWriter::new(std::fs::File::create(std::env::args().nth(1).unwrap()).unwrap());
    for v in model
        .transition
        .iter()
        .chain(&model.output_loading())
        .chain(&grid)
        .copied()
        .chain(trend.cycle.iter().map(|v| v.unwrap()))
    {
        file.write_all(&v.to_le_bytes()).unwrap();
    }
    file.flush().unwrap();
    for _ in 0..10 {
        let start = Instant::now();
        if serial {
            filter.profile(&trend.cycle, &grid, &mut scores).unwrap();
        } else {
            filter.parallel(&trend.cycle, &grid, &mut scores).unwrap();
        }
        let elapsed = start.elapsed().as_nanos();
        let values: Vec<_> = scores.iter().map(|e| e.log_likelihood).collect();
        println!("{elapsed} {values:?}");
    }
}
