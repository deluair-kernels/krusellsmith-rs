# krusellsmith-rs

A dependency-free Rust solver for a discrete-time incomplete-markets economy with aggregate productivity risk. Use nonlinear simulation for precautionary saving and distribution dynamics, or a local state-space approximation for likelihood evaluation.

## Run

```sh
cargo build --release --bin krusellsmith
target/release/krusellsmith histogram
target/release/krusellsmith panel 100000
target/release/krusellsmith vfi
target/release/krusellsmith linear 2
```

The first three commands estimate the aggregate law over 10,000 periods with 1,000 discarded. The VFI command uses a discrete choice grid, damping 0.25 and coefficient tolerance 0.001. EGM uses 0.6 and 0.00001. The linear command accepts an optional file of whitespace-separated log capital deviations after the moment order. It uses regime 0, persistence 0.9, innovation standard deviation 0.01 and measurement standard deviation 0.001. All defaults are computational examples, with no empirical calibration implied.

In a separate Rust project, add `krusellsmith-core = { git = "https://github.com/deluair/krusellsmith-rs" }` under `[dependencies]`.

```rust
use krusellsmith_core::{Config, Model, Result};

fn main() -> Result<()> {
    let model = Model::default();
    let eq = model.equilibrium([[0.05, 0.97]; 2], Config::default())?;
    println!("{:?}", eq.diagnostics);
    let local = model.perturb(0, 2, 0.9)?;
    let impact = local.step(&[0.0; 5], 0.01)?;
    println!("{impact:?}");
    Ok(())
}
```

## Economy and solution

With employment share $L=1-u_z$ and capital intensity $k=K/L$, competitive prices are
$R=1-\delta+\alpha A_z k^{\alpha-1}$ and $w=(1-\alpha)A_z k^\alpha$.
Unemployed households receive $bw$ and workers receive $w(1-bu_z/L)$.
Conditional job loss is $(u_{z'}-u_z p_{00})/L$, where $p_{00}$ is unemployment persistence for the regime pair. This preserves the target unemployment share in the continuum.

* **Krusell–Smith.** Households forecast $\log K'=a_z+b_z\log K$. For each next asset, EGM inverts $c=(\beta E[R' (c')^{-\gamma}])^{-1/\gamma}$ and interpolates savings from $(a'+c-y)/R$ back to the asset grid. VFI instead maximizes CRRA utility plus discounted continuation value over affordable grid points. Both integrate over employment and regime transitions.
* **Distribution.** Young histogram transport splits each saving choice linearly across neighboring nodes before applying conditional job probabilities. A panel instead tracks continuous savings and individual employment draws. Both engines reset the same aggregate random stream each iteration. Regime-specific least squares update the law with damping. Convergence uses the largest undamped coefficient gap.
* **Accuracy.** The [Den Haan diagnostic](https://wouterdenhaan.com/papers/accuracy.pdf) starts at realized capital after burn-in and iterates forecasts without resetting. Mean and maximum absolute log errors and one-step log RMSE use natural logs. The reported R² belongs to each refitted regression.
* **Local aggregate risk.** Following the distribution reduction in [Winberry](https://www.thomaswinberry.com/research/winberryAlgorithm.pdf), each employment group has grid probabilities proportional to $\exp(\sum_{j=1}^d \theta_j(a/a_{max})^j)$. A damped Newton solve with the feature covariance matches raw moments. The stationary closure jointly iterates household savings and transported moments. Reiter-style first-order policy iteration uses the analytic moment-to-density derivative and centered differences of transport and household decisions. For state deviations $x$, savings response $Gx$ and transition $Hx$, the expected future savings response is $GHx$. The last state is AR(1) log productivity. A scalar-observation Kalman filter evaluates the conditional Gaussian likelihood from a known initial steady state.

## Histogram benchmark

One replay of 10,000 equilibrium transitions across 160 assets and two employment states. The [measurement record](benchmarks/results.json) includes all nine timed samples after one warmup, host and compiler versions. Timers exclude compilation, process launch, the ALM solve and preparation of destinations and weights. Clang uses `-O3 -ffp-contract=off` to preserve arithmetic order. NumPy uses interleaved weighted bincounts. SciPy independently checks the initial sparse transition outside the measured samples.

<!-- measurements -->

Measured on Apple M5 Max.

| Kernel | Median (ms) | Rust speedup |
| --- | ---: | ---: |
| Rust | 3.710833 | 1.00× |
| Clang C | 9.424000 | 2.54× |
| Python / NumPy | 41.262916 | 11.12× |

All three checksums equal `212.21496844913742`.

<!-- end measurements -->

The checksum is the final mass vector dotted in order with one-based cell indices. Rust also checks the complete vector against the original simulation. These speedups apply only to histogram transport.

## Scope and verification

The nonlinear economy has two aggregate regimes, two employment states, a zero borrowing floor and a finite asset ceiling. Forecasts outside the aggregate grid fail. Check grid sensitivity and boundary mass before inference. Finite panels use regime labor shares for prices. The local model fixes the employment chain, uses a discrete counting measure and linearizes around zero aggregate innovation. High moments can be ill-conditioned. First-order responses omit volatility-induced shifts in the mean. The likelihood supports external parameter search for a single observable. There is no Dynare parser or general DSGE equation compiler.

Run `scripts/verify.sh` locally with stable Rust, rustfmt, Clippy, Bash, Clang, Git and uv on a little-endian host. It exercises all CLI solvers, including the full panel, and regenerates the measurements. See the [ledger](docs/CODEBASE_LEDGER.md) for verification details.
