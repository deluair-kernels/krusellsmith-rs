#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
for file in .github/workflows/*.{yml,yaml}; do
  if [[ -e "$file" ]]; then echo "Hosted CI forbidden: $file" >&2; exit 1; fi
done
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE)$'; then
  echo "Tracked runner artifact" >&2
  exit 1
fi
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo build --release --bins
target/release/krusellsmith histogram
target/release/krusellsmith vfi
target/release/krusellsmith panel 100000
for order in 1 2 3 4 5 6; do
  target/release/krusellsmith linear "$order" > "target/linear-$order.log"
  cut -d " " -f 1-2 "target/linear-$order.log"
done
clang -O3 -ffp-contract=off -Wall -Wextra -Werror benchmarks/reference.c -o target/reference
uv run --with numpy --with scipy python benchmarks/check.py
