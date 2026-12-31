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
        let checksum: f64 = a.iter().enumerate().map(|(i, x)| (i + 1) as f64 * x).sum();
        println!("{elapsed} {checksum}");
    }
}
