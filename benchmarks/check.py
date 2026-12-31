"""Verify empirical inference and time GDP profiling and equilibrium transport."""

import datetime
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
import statsmodels.api as sm
from scipy.sparse import coo_matrix

N, T = 160, 10_000
BLOCK = np.dtype([("p", "<f8"), ("index", "<i8", N), ("weight", "<f8", N)])


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


DATA = Path("data/GDPC1.csv")
CLI = "target/release/krusellsmith"
RUST = "target/release/kernel"
C = "target/reference"
R = shutil.which("Rscript")


def native(*args):
    rows = [line.split(maxsplit=1) for line in output(*args).splitlines()]
    return [(int(ns), np.array(json.loads(values))) for ns, values in rows]


def replay(path):
    with path.open("rb") as file:
        init = np.fromfile(file, "<f8", 2 * N)
        blocks = np.fromfile(file, BLOCK).reshape(T, 2)
    j = blocks["index"].reshape(T, -1)
    dst = np.stack((j, j + 1), axis=-1).reshape(T, -1)
    weights = blocks["weight"].reshape(T, -1)
    prob = np.repeat(blocks["p"], 2 * N, axis=1)
    flows = np.empty((2 * N, 2))
    flat = flows.ravel()
    a, b = init.copy(), init.copy()
    # Check a sparse transition independently, including its column sums.
    w = np.stack((1 - weights[0], weights[0]), axis=-1).ravel()
    mat = coo_matrix(
        (
            np.r_[w * prob[0], w * (1 - prob[0])],
            (np.r_[dst[0], dst[0] + N], np.tile(np.repeat(np.arange(2 * N), 2), 2)),
        ),
        shape=(2 * N, 2 * N),
    ).tocsr()
    np.testing.assert_allclose(mat.sum(axis=0), 1, rtol=1e-14)
    expected = mat @ init
    for run in range(10):
        a[:] = init
        start = time.perf_counter_ns()
        for index, weight, p in zip(dst, weights, prob):
            np.multiply(a, weight, out=flows[:, 1])
            np.subtract(a, flows[:, 1], out=flows[:, 0])
            b[:N] = np.bincount(index, flat * p, minlength=N)
            b[N:] = np.bincount(index, flat * (1 - p), minlength=N)
            a, b = b, a
            if expected is not None:
                np.testing.assert_allclose(a, expected, atol=1e-15)
                expected = None
        elapsed = time.perf_counter_ns() - start
        assert a.min() >= 0 and abs(a.sum() - 1) < 1e-11
        yield elapsed, a.copy()


def profile(path, empirical, parity):
    raw = np.fromfile(path, "<f8")
    A = raw[:25].reshape(5, 5).T.copy()
    L, grid, data = raw[25:30], raw[30:542], raw[542:]
    assert data.shape == (319,)
    y = np.log(np.loadtxt(DATA, delimiter=",", skiprows=1, usecols=1))
    t = np.arange(y.size)
    X = sm.add_constant(t)
    fit = sm.OLS(y, X).fit()
    parity["cycle"] = float(np.max(abs(data - fit.resid)))
    checks = {"OLS": fit.bse[1]}
    for method in ("HC0", "HC1", "HC2", "HC3"):
        checks[method] = fit.get_robustcov_results(cov_type=method).bse[1]
    checks["HAC4"] = fit.get_robustcov_results(cov_type="HAC", maxlags=4).bse[1]
    groups = t // 20
    checks["CRV1"] = fit.get_robustcov_results(cov_type="cluster", groups=groups).bse[1]
    # Independent full within-cluster hat matrices for CR2 and CR3.
    pinv = np.linalg.pinv(X)
    for method, power in (("CRV2", -0.5), ("CRV3", -1.0)):
        var = 0
        for group in np.unique(groups):
            use = groups == group
            d, U = np.linalg.eigh(np.eye(sum(use)) - X[use] @ pinv[:, use])
            var += (pinv[1, use] @ U @ (d**power * (U.T @ fit.resid[use]))) ** 2
        if method == "CRV3":
            var *= groups.max() / (groups.max() + 1)
        checks[method] = math.sqrt(var)
    # Identical SplitMix64 resampling, independent centered slope formula.
    z = (
        np.arange(1, 999 * len(y) + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        + 42
    )
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    ix = (((z ^ (z >> 31)) >> 11) * (len(y) / 2**53)).astype(int).reshape(999, -1)
    dt = ix - ix.mean(axis=1, keepdims=True)
    checks["pairs"] = np.std((dt * y[ix]).sum(axis=1) / (dt * dt).sum(axis=1), ddof=1)
    for k, val in checks.items():
        parity[k] = float(abs(100 * val - empirical["se_log_pct"][k]))
    parity["trend_log_pct"] = float(
        abs(100 * fit.params[1] - empirical["trend_log_pct"])
    )
    assert all(v <= 1e-10 for v in parity.values()), parity
    for _ in range(10):
        start = time.perf_counter_ns()
        x = np.zeros((grid.size, 5))
        P = np.zeros((grid.size, 5, 5))
        ss = np.zeros_like(grid)
        logdet = np.zeros_like(grid)
        r = grid**2
        for obs in data:
            x = x @ A.T
            P = A @ P @ A.T
            P[:, -1, -1] += 1
            v = P @ L
            s = v @ L + r
            e = obs - x @ L
            logdet += np.log(s)
            ss += e * e / s
            gain = v / s[:, None]
            x += gain * e[:, None]
            P -= gain[:, :, None] * v[:, None, :]
        variance = ss / data.size
        sigma = np.sqrt(variance)
        noise = grid * sigma
        scores = -0.5 * (data.size * (1 + np.log(2 * np.pi * variance)) + logdet)
        elapsed = time.perf_counter_ns() - start
        best = scores.argmax()
        for k, val in (
            ("log_likelihood", scores[best]),
            ("sigma", sigma[best]),
            ("noise", noise[best]),
            ("grid_index", best),
        ):
            assert abs(empirical[k] - val) <= 1e-10
        yield elapsed, scores


def measure(path, task, empirical, parity):
    args = (DATA,) if task == "profile" else ()
    runs = {"rust": native(RUST, path, *args), "clang": native(C, path, *args)}
    if args:
        runs["rust_serial"] = native(RUST, path, DATA, "serial")
        runs["clang_serial"] = native(C, path, DATA, "serial")
        runs["numpy"] = list(profile(path, empirical, parity))
    else:
        runs["numpy"] = list(replay(path))
    if R:
        runs["R"] = native(R, "--vanilla", "benchmarks/reference.R", path, task)
    expected = runs["rust"][0][1]
    assert expected.shape == ((512,) if args else (320,))
    weights = np.ones(512) / 512 if args else np.arange(1, 321)

    def digest(v):
        return math.fsum(weights * v)

    engines = {}
    for key, rows in runs.items():
        assert len(rows) == 10
        samples = [ns for ns, _ in rows[1:]]
        errors, diffs = [], []
        for ns, values in rows:
            assert (
                ns > 0 and values.shape == expected.shape and np.isfinite(values).all()
            )
            errors.append(float(np.max(abs(values - expected))))
            diffs.append(abs(digest(values) - digest(expected)))
        assert max(errors + diffs) <= 1e-10, (key, max(errors), max(diffs))
        engines[key] = {
            "ns": samples,
            "median_ms": statistics.median(samples) / 1e6,
            "checksum": digest(rows[0][1]),
            "checksum_abs_diff": max(diffs),
            "max_abs_diff": max(errors),
        }
        base = "rust_serial" if key.endswith("_serial") else "rust"
        engines[key]["rust_speedup"] = (
            engines[key]["median_ms"] / engines[base]["median_ms"]
        )
    print(task, {k: round(e["rust_speedup"], 3) for k, e in engines.items()})
    return {
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "engines": engines,
    }


def table(result):
    emp = result["empirical"]
    lines = [
        "### US real GDP, 1947 Q1 through 2026 Q3",
        "",
        "| Statistic | Estimate |",
        "|---|---:|",
    ]
    for label, field in (
        ("Quarters", "observed"),
        ("Quarterly trend (100 × log slope)", "trend_log_pct"),
        ("RMS log deviation × 100", "rms_cycle_pct"),
        ("TFP innovation SD", "sigma"),
        ("Measurement SD", "noise"),
        ("Conditional log likelihood", "log_likelihood"),
    ):
        lines.append(f"| {label} | {emp[field]:.10g} |")
    lines += ["", "| Trend SE (log percentage points) | Value |", "|---|---:|"]
    for key, value in emp["se_log_pct"].items():
        lines.append(f"| {key} | {value:.9f} |")
    lines += [
        "",
        f"### In-process timings on {result['cpu']}",
        "",
        "| Kernel | Engine | Median ms | Rust speedup | Checksum | Abs. checksum Δ | Max abs. Δ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for task, title in (("profile", "GDP profile"), ("histogram", "Transport")):
        for name, m in result[task]["engines"].items():
            label = {
                "rust": "Rust",
                "clang": "Clang C",
                "numpy": "Python / NumPy",
                "R": "R",
                "rust_serial": "Rust (1)",
                "clang_serial": "Clang C (1)",
            }[name]
            if task == "profile" and name in ("rust", "clang"):
                label += " (4)"
            lines.append(
                f"| {title} | {label} | {m['median_ms']:.6f} | {m['rust_speedup']:.2f}× | "
                f"{m['checksum']:.17g} | {m['checksum_abs_diff']:.3g} | {m['max_abs_diff']:.3g} |"
            )
    return "\n".join(lines)


def main():
    if not __debug__ or sys.byteorder != "little":
        raise RuntimeError("requires assertions and a little-endian host")
    sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
    assert sha in Path("data/MANIFEST.md").read_text()
    empirical = json.loads(output(CLI, "empirical", DATA))
    assert not empirical["unavailable"]
    with tempfile.TemporaryDirectory(dir="target") as folder:
        test = Path(folder) / "quarterly.json"
        obs = np.loadtxt(DATA, delimiter=",", skiprows=1, usecols=1)
        test.write_text(
            json.dumps(
                [{"output": None if t == 100 else value} for t, value in enumerate(obs)]
            )
        )
        missing = json.loads(output(CLI, "empirical", test, "output"))
        assert missing["observed"] == 318 and missing["periods"] == 319
    for order in range(1, 7):
        log = Path(f"target/linear-{order}.log")
        if log.exists():
            A = np.array(json.loads(log.read_text().split("(columns)=")[1]))
            A = A.reshape(2 * order + 1, -1).T
            assert max(abs(np.linalg.eigvals(A))) < 1
            np.testing.assert_allclose(A[-1], [0] * (2 * order) + [0.9], atol=1e-12)
    result = {
        "utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "host": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string")
        if sys.platform == "darwin"
        else platform.processor() or platform.machine(),
        "versions": {
            "rust": output("rustc", "-V"),
            "clang": output("clang", "--version").splitlines()[0],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "statsmodels": sm.__version__,
            "R": output(R, "--version") if R else None,
        },
        "rustflags": os.environ.get("RUSTFLAGS"),
        "clang_flags": os.environ.get("CFLAGS"),
        "dataset": str(DATA),
        "sha256": sha,
        "empirical": empirical,
        "inference_abs_diff": {},
        "warmup": 1,
        "runs": 9,
        "tolerance": 1e-10,
        "profile_shape": {
            "quarters": 319,
            "ratios": 512,
            "state_dimension": 5,
            "candidate_quarters": 319 * 512,
        },
        "transport_shape": {"periods": T, "asset_nodes": N, "employment_states": 2},
    }
    with tempfile.TemporaryDirectory(dir="target") as folder:
        for task in ("profile", "histogram"):
            result[task] = measure(
                Path(folder) / (task + ".bin"),
                task,
                empirical,
                result["inference_abs_diff"],
            )
    path = Path("benchmarks/results.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    readme = Path("README.md")
    before, rest = readme.read_text().split("<!-- measurements -->")
    _, after = rest.split("<!-- end measurements -->")
    readme.write_text(
        before
        + "<!-- measurements -->\n\n"
        + table(json.loads(path.read_text()))
        + "\n\n<!-- end measurements -->"
        + after
    )


if __name__ == "__main__":
    main()
