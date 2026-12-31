# Codebase ledger

## Module map

| Path | Responsibility |
| --- | --- |
| `crates/krusellsmith-core/src/lib.rs` | Model validation, balanced transfers, competitive prices, interpolated EGM and discrete VFI. Policy storage varies fastest by asset, then employment, capital and regime. |
| `crates/krusellsmith-core/src/simulation.rs` | Young transport, panel simulation with separate SplitMix64 streams, centered online OLS, recursive forecast errors and damped ALM iteration. |
| `crates/krusellsmith-core/src/perturb.rs` | Exponential-family fitting, stationary closure, linear policy feedback and conditional log likelihood. State order is unemployed moments, employed moments, log productivity. Matrices are column-major. |
| `crates/krusellsmith-cli/src/main.rs` | Solver dispatch and numeric observation input. |
| `benchmarks/` | Rust kernel timer and block export, Clang replay, NumPy replay, SciPy sparse cross-check and measured results. |
| `scripts/verify.sh` | Local release gate. Rewrites the JSON and README measurement table from the same run. |

## Verified 2026-12-30

* Release doctests checked final histogram mass, nonnegativity, employment shares, aggregate capital, common aggregate shocks and independently accumulated recursive maximum error. The local-model example checked moment recovery, shock timing and the initial Gaussian likelihood.
* Seed 42, 10,000 periods, 1,000 discarded. EGM converged in eight ALM iterations for both histogram and 100,000-agent panel. Discrete VFI converged in 17 with its looser CLI tolerance. These are fixed-point checks on the supplied model settings.
* Resolved higher-order projection failures with a convex dual line search, diagonal covariance scaling and the analytic density derivative. For moment feature vector $f$, mean $m$ and probability $p_i$, the derivative is $p_i(f_i-m)^T\operatorname{Cov}(f)^{-1}$. Central differences are applied to the resulting transport and EGM directions.
* Regime 0, log productivity persistence 0.9. Orders 1 through 6 converged with maximum response update below 0.000002. Independent SciPy eigenvalue checks on the CLI matrices found spectral radii below one and verified the last row. The one-moment steady capital differs materially from the higher orders. Check sensitivity before estimation.
* The replay uses the converged histogram policy and realized aggregate path. Rust checks every final cell against the solver. The three implementations agree on the weighted checksum in [results.json](../benchmarks/results.json). Kernel timing excludes policy evaluation and interpolation setup.

The defaults are illustrative. No external empirical estimate or exact replication of a paper's calibration has been verified.
