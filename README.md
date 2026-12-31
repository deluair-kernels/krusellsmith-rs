# krusellsmith-rs

Solve a discrete-time incomplete-markets economy with two aggregate productivity regimes and idiosyncratic employment risk. The nonlinear solver tracks the wealth distribution and estimates a perceived law for capital. A separate first-order solver compresses the distribution into moments and fits shock scales to an observed quarterly series.

## Run

```sh
cargo build --locked --release --bin krusellsmith
target/release/krusellsmith empirical data/GDPC1.csv GDPC1
target/release/krusellsmith histogram
target/release/krusellsmith panel 100000
target/release/krusellsmith vfi
target/release/krusellsmith linear 2
```

`empirical FILE [column]` reads positive output levels from a CSV with headers or a JSON array of objects. The default column is `GDPC1`. Supply one record per quarter, oldest first. The reader uses row order and ignores date labels. Represent gaps explicitly with CSV fields such as `NA`, `NaN`, `.` or an empty field, or JSON `null`. A missing quarter advances the state without updating on an observation. The command writes JSON. For example, to exercise a gap on the bundled data, run

```sh
python3 - <<'PY'
import csv, json
with open("data/GDPC1.csv") as f:
    rows = list(csv.DictReader(f))
rows[100]["GDPC1"] = None
with open("target/gapped.json", "w") as f:
    json.dump(rows, f)
PY
target/release/krusellsmith empirical target/gapped.json
```

`histogram`, `panel` and `vfi` run 10,000 periods and discard 1,000. Discrete VFI uses damping 0.25 and coefficient tolerance 0.001. EGM uses 0.6 and 0.00001. `linear ORDER [file]` prints the local transition and optionally evaluates whitespace-separated log **capital deviations** with innovation SD 0.01 and measurement SD 0.001. Both local commands use regime 0 and TFP persistence 0.9. Order counts distribution moments per employment state. Perturbation is first order throughout.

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

## Evidence and performance

The [BEA real GDP snapshot](data/MANIFEST.md) has 319 quarterly observations. Regressing log GDP on an intercept and a quarterly index gives a trend of **0.762 log percentage points per quarter**. Serial dependence matters for interpreting the trend. A four-lag Bartlett HAC standard error is about 2.6 times the conventional OLS estimate.

The log trend residual is the observed output deviation. With fixed labor, the measurement equation is $y_t=\hat A_t+\alpha\hat K_t+\epsilon_t$. For each measurement-to-innovation SD ratio (zero plus 511 log-spaced points from 0.001 to 100), the filter normalizes TFP innovation variance to one. For each observed quarter, divide the squared forecast error by its predicted variance. The mean of these ratios estimates TFP innovation variance. The maximum occurs at **zero measurement noise**, a grid boundary. This finding is conditional on the assumed persistence, technology, trend and known initial state. It gives little basis for a precise estimate of measurement noise.

Trend standard errors include HC0–HC3, HAC with actual row distances, one-way clusters of 20 consecutive quarters starting in 1947 Q1, and 999 pairs bootstrap draws with seed 42. CRV1 uses the finite-sample correction, CRV2 adjusts by the inverse square root of residual leverage blocks and CRV3 uses their inverse with the $(G-1)/G$ factor. The pairs bootstrap treats observations as independent. The trend SEs do not cover fitted shock scales. The CLI reports undefined covariance estimates under `unavailable`.

<!-- measurements -->

### US real GDP, 1947 Q1 through 2026 Q3

| Statistic | Estimate |
|---|---:|
| Quarters | 319 |
| Quarterly trend (100 × log slope) | 0.7618685081 |
| RMS log deviation × 100 | 7.649129363 |
| TFP innovation SD | 0.01345350654 |
| Measurement SD | 0 |
| Conditional log likelihood | 921.7750515 |

| Trend SE (log percentage points) | Value |
|---|---:|
| CRV1 | 0.024771543 |
| CRV2 | 0.026774510 |
| CRV3 | 0.029016125 |
| HAC4 | 0.012255522 |
| HC0 | 0.005620689 |
| HC1 | 0.005638392 |
| HC2 | 0.005649458 |
| HC3 | 0.005678388 |
| OLS | 0.004665352 |
| pairs | 0.005710864 |

### In-process timings on Apple M4

| Kernel | Engine | Median ms | Rust speedup | Checksum | Abs. checksum Δ | Max abs. Δ |
|---|---|---:|---:|---:|---:|---:|
| GDP profile | Rust (4) | 1.836292 | 1.00× | 773.82065289451771 | 0 | 0 |
| GDP profile | Clang C (4) | 2.315000 | 1.26× | 773.82065289451782 | 1.14e-13 | 9.32e-12 |
| GDP profile | Rust (1) | 4.019792 | 1.00× | 773.82065289451771 | 0 | 0 |
| GDP profile | Clang C (1) | 5.092000 | 1.27× | 773.82065289451782 | 1.14e-13 | 9.32e-12 |
| GDP profile | Python / NumPy | 36.943708 | 20.12× | 773.82065289451782 | 1.14e-13 | 9.09e-12 |
| GDP profile | R | 23.934126 | 13.03× | 773.82065289451782 | 1.14e-13 | 9.09e-12 |
| Transport | Rust | 4.663167 | 1.00× | 212.21496844913742 | 0 | 0 |
| Transport | Clang C | 10.904000 | 2.34× | 212.21496844913742 | 0 | 0 |
| Transport | Python / NumPy | 48.944958 | 10.50× | 212.21496844913742 | 0 | 0 |
| Transport | R | 368.922234 | 79.11× | 212.21496844913742 | 0 | 0 |

<!-- end measurements -->

### How to read the timings

[results.json](benchmarks/results.json) records one warmup followed by nine timed calls per implementation, with versions, flags, hashes, samples and maximum differences. The table is generated from that file. Timers exclude process startup, I/O, compilation, model solution and input preparation.

* **GDP profile** runs the five-state covariance and mean recursions on the entire historical series at each of 512 candidate ratios. That makes 163,328 candidate-quarter updates over 319 distinct quarters. The checksum is the mean of the 512 profiled log likelihoods. Rust uses blocks of 16 candidates and skips structural zeros in the TFP transition and output equation. C uses blocks of 32 and dense products. Both use one or four threads, including thread creation and joins. Python uses batched NumPy matrix products. R uses a vectorized Kronecker transition. The parallel Rust median is the baseline for Python and R. Native speedups compare equal thread counts.
* **Transport** replays a simulated EGM equilibrium for 10,000 periods, 160 assets and two employment states. All engines start from the same mass and precomputed interpolation destinations, weights and job probabilities. Rust and C scatter, NumPy uses weighted bincounts and R groups flows with rowsum. The checksum weights final cell masses by their one-based indices. This kernel runs serially.
* Each run must match Rust within $10^{-10}$ in both the checksum and **every** likelihood or mass entry. The gate also checks the initial transition against SciPy sparse multiplication, compares trend estimates and covariance calculations with statsmodels and NumPy, and checks all six local transition matrices for stability. Clang uses `-O3 -mcpu=native -ffp-contract=off` on Apple silicon. Rust uses native CPU targeting, optimization level 3, fat LTO and one codegen unit.

These are kernel comparisons with independent C, Python and R implementations. They do not time a full estimation in Dynare or an original MATLAB or Fortran implementation.

## Accuracy and limits

The equilibrium diagnostics include one-step and recursive log errors on the estimation path (seed 42) and an independent simulation (seed 43), regime-specific HAC4 coefficient SEs, and maximum and RMS consumption-equivalent Euler errors. At the asset bounds the latter count only violations of the one-sided optimality condition. These are unweighted grid diagnostics. On the default grid the maximum is about 0.028% for histogram EGM and 18.5% for discrete VFI. The discrete choice grid can give a poor continuous Euler fit even after the aggregate law converges.

The nonlinear economy has a zero borrowing floor and a finite asset ceiling. Forecasts outside the aggregate grid fail. Finite panels use regime labor shares for prices. Check grid sensitivity and boundary mass before inference. The independent simulation tests the fixed law under fresh model shocks. It does not measure forecast accuracy on historical GDP. The local model fixes the employment chain, uses a discrete counting measure and linearizes around zero aggregate innovation. High moments can be ill-conditioned. First-order responses omit volatility-induced shifts in the mean. GDP scale fitting uses two moments per employment group, a single observable and illustrative structural parameters. There is no Dynare parser, general DSGE equation compiler, monetary policy block or OccBin solver.

## Verify locally

Run `./scripts/verify.sh` on a little-endian host with stable Rust, rustfmt, Clippy, Bash, Clang, Git and Python 3.11+ with NumPy, SciPy and statsmodels. It uses `/tmp/sota-venv/bin/python` when present and otherwise `python3`. Set `PYTHON` to an interpreter path to override. Rscript runs automatically when installed. The gate includes the billion-agent-period panel per ALM iteration and rewrites both measurement files. See the [codebase ledger](docs/CODEBASE_LEDGER.md).
