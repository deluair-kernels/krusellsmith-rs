#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export RUSTFLAGS="-C target-cpu=native"
case "$(uname -m)" in
    arm64|aarch64) native=-mcpu=native ;;
    *) native=-march=native ;;
esac
export CFLAGS="-O3 $native -ffp-contract=off -pthread -Wall -Wextra -Werror"
python="${PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$python" ]]; then python=python3; fi
for file in .github/workflows/*.{yml,yaml}; do
  if [[ -e "$file" ]]; then echo "Hosted CI forbidden: $file" >&2; exit 1; fi
done
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.events\.jsonl|\.last\.md|.*\.(DONE|log|dta))$|(^|/)(target|__pycache__)/'; then
  echo "Tracked runner artifact" >&2
  exit 1
fi
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --release
cargo build --locked --release --bins
target/release/krusellsmith histogram
target/release/krusellsmith vfi
target/release/krusellsmith panel 100000
for order in 1 2 3 4 5 6; do
  target/release/krusellsmith linear "$order" > "target/linear-$order.log"
  cut -d " " -f 1-2 "target/linear-$order.log"
done
clang $CFLAGS benchmarks/reference.c -lm -o target/reference
"$python" benchmarks/check.py
git diff --check
