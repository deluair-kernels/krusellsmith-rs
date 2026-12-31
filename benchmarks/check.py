"""Replay the actual equilibrium transport blocks in identical accumulation order."""

import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import coo_matrix

N, T = 160, 10_000
BLOCK = np.dtype([("p", "<f8"), ("index", "<i8", N), ("weight", "<f8", N)])


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def native(exe, path):
    rows = [line.split() for line in output(exe, path).splitlines()]
    assert len(rows) == 10
    return [(int(ns), float(value)) for ns, value in rows]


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
        checksum = 0.0
        for i, mass in enumerate(a):
            checksum += (i + 1) * float(mass)
        yield elapsed, checksum


def main():
    assert sys.byteorder == "little"
    with tempfile.TemporaryDirectory(dir="target") as folder:
        path = Path(folder) / "transport.bin"
        runs = {
            "rust": native("target/release/kernel", path),
            "clang": native("target/reference", path),
            "numpy": list(replay(path)),
        }
    checks = {v for rows in runs.values() for _, v in rows}
    assert len(checks) == 1, checks
    cpu = (
        output("sysctl", "-n", "machdep.cpu.brand_string")
        if sys.platform == "darwin"
        else platform.processor() or platform.machine()
    )
    result = {
        "host": platform.platform(),
        "cpu": cpu,
        "versions": {
            "rust": output("rustc", "-V"),
            "clang": output("clang", "--version").splitlines()[0],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "kernel": "histogram transport",
        "periods": T,
        "asset_nodes": N,
        "employment_states": 2,
        "warmup": 1,
        "runs": 9,
    }
    for name, rows in runs.items():
        samples = [ns for ns, _ in rows[1:]]
        result[name] = {
            "ns": samples,
            "median_ns": statistics.median(samples),
            "checksum": rows[0][1],
            "hex": rows[0][1].hex(),
        }
    result["rust_speedup"] = {
        name: result[name]["median_ns"] / result["rust"]["median_ns"]
        for name in ("clang", "numpy")
    }
    Path("benchmarks/results.json").write_text(json.dumps(result, indent=2) + "\n")
    readme = Path("README.md")
    before, rest = readme.read_text().split("<!-- measurements -->")
    _, after = rest.split("<!-- end measurements -->")
    table = [
        f"Measured on {cpu}.",
        "",
        "| Kernel | Median (ms) | Rust speedup |",
        "| --- | ---: | ---: |",
    ]
    for key, label in (
        ("rust", "Rust"),
        ("clang", "Clang C"),
        ("numpy", "Python / NumPy"),
    ):
        median = result[key]["median_ns"] / 1e6
        ratio = result["rust_speedup"].get(key, 1.0)
        table.append(f"| {label} | {median:.6f} | {ratio:.2f}× |")
    table.extend(["", f"All three checksums equal `{result['rust']['checksum']}`."])
    readme.write_text(
        before
        + "<!-- measurements -->\n\n"
        + "\n".join(table)
        + "\n\n<!-- end measurements -->"
        + after
    )
    print("Exact parity", checks, "Rust speedups", result["rust_speedup"])


if __name__ == "__main__":
    main()
