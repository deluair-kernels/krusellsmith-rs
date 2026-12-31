# Codebase ledger

## 2026-12-31 upgrade

The original solver already had both household methods, two simulation engines, recursive forecast diagnostics and a first-order moment closure. Its timing harness only measured a simulated transport replay. Its observation file contained whitespace-separated capital deviations. The new empirical path connects quarterly output to the local transition and compares complete likelihood profiles across four implementations.

| Path | Responsibility and invariants |
|---|---|
| `crates/krusellsmith-core/src/lib.rs` | Model validation, balanced transfers, prices, EGM and VFI. Assets vary fastest, then employment, capital and regime. EGM checks marginal utility and grid monotonicity. VFI exploits increasing differences and searches all affordable choices above the previous lower bound, including that bound. Euler errors compare actual consumption to its implied value at each policy node. |
| `simulation.rs` | Young transport and continuous-agent simulation with separate SplitMix64 streams. Panel assets, jobs and previous cell indices occupy separate arrays. The search walks from the previous cell in either direction. Centered online OLS updates the damped law. An SVD refit retains calendar indices within each regime for HAC. |
| `perturb.rs` | Conditional exponential families, stationary equilibrium, local responses and scalar Kalman likelihoods. Column-major transition. State order is unemployed moments, employed moments, log TFP. The output loading multiplies capital deviations by the capital share and adds log TFP. |
| `empirical.rs` | Named CSV and JSON records, missing-value normalization and log-linear trend. Only observed rows enter OLS. Time gaps survive detrending. |
| `inference.rs` | Thin SVD with threshold n × machine epsilon × largest singular value. Minimum-norm estimates survive collinearity. Unidentified covariance, singular leverage blocks and rank-deficient bootstrap draws return errors. CRV2/3 use the small Gram matrix of each cluster's left singular vectors. |
| `profile.rs` | Five-state conditional scale likelihood. Sixteen contiguous lanes per block, triangular covariance updates, bounded products for log determinants and up to four scoped workers. Each worker writes disjoint candidates. No heap allocation per period. |
| `crates/krusellsmith-cli/src/main.rs` | Nonlinear diagnostics, independent simulation, linear transition and capital data, empirical JSON report. |
| `data/` | Frozen quarterly GDP snapshot and provenance. |
| `benchmarks/` | Kernel timer/exporter, pthread C and base R implementations, Python reference and checks, generated JSON. |
| `scripts/verify.sh` | Local gate with Cargo.lock, formatting, warnings as errors, tests, all CLI modes, native compilation, empirical checks and timed comparisons. Regenerates the README tables and results. |

## Numerical checks

* The distribution derivative at node i is $p_i(f_i-m)^T\operatorname{Cov}(f)^{-1}$. The household and transport directions use centered differences. Orders 1 through 6 must converge and their transition eigenvalues must lie inside the unit circle. The last row is checked against the assumed AR(1). Steady capital is about 5.962 at order one and about 5.231 at orders two through six.
* Tests check histogram mass, employment, capital, common aggregate shocks, recursive errors, constrained Euler errors, infeasible moments, singular designs, singleton cluster identities, lag gaps, bootstrap reproducibility, input failures and prediction across missing dates. Scalar and batched likelihoods are checked with a partial block and missing measurements.
* On the default training path, seed 42, the two EGM runs converge in eight iterations and VFI in 17. The maximum recursive absolute log errors are about 0.00444 for histogram EGM, 0.00492 for panel EGM and 0.02266 for VFI. The CLI also evaluates the unchanged law on seed 43.
* The empirical gate checks detrending and slope SEs against statsmodels, full cluster leverage eigendecompositions and an independent vectorized pairs bootstrap. It also reads a JSON copy with a missing quarter and confirms the total and observed counts.
* The [measurement record](../benchmarks/results.json) includes source and kernel input hashes. The GDP binary contains the column-major transition, output loading, ratio grid and detrended levels in logs. The transport binary starts with 320 masses, followed by two blocks per date containing a probability, 160 unsigned 64-bit indices and 160 weights. All floating-point fields are little-endian doubles.
* Timers cover the recursions, including native worker management. Preparation, process launch, file access and output comparison are excluded. Each engine emits its full result vector after each call. The gate compares all entries and checksums with absolute tolerance 1e-10, including warmup. Timings are observations on the named host and can vary with load.

## Interpretation

The GDP exercise fixes structural parameters and profiles two shock scales after detrending. A boundary estimate requires caution. Trend SEs are conditional regression diagnostics. The first-order fixed-employment-chain model and the nonlinear regime model solve different approximations. Matching kernel outputs cannot establish structural identification or replicate an entire published calibration.
