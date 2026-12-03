#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

WORK_DIR="${WORK_DIR:-datasets/ready/Porto/_fmm_work}"
OUT_DIR="${OUT_DIR:-datasets/ready/Porto/MulT-TTE}"
INPUT_CSV="${INPUT_CSV:-datasets/rawgps/Porto/train.csv}"
NET_DIR="${NET_DIR:-models/MulT-TTE/data/porto/network-porto}"
MAX_TRIPS="${MAX_TRIPS:-0}"

run_py() {
  if command -v uv >/dev/null 2>&1; then
    uv run --python 3.11 --with pyshp --with pyproj --with numpy python "$@"
  else
    python3 "$@"
  fi
}

echo "[1/5] Building FMM Docker image (porto-fmm:latest)..."
docker build -t porto-fmm:latest "$SCRIPT_DIR"

echo "[2/5] Building FMM network shapefile (UTM 29N / EPSG:32629)..."
run_py "$SCRIPT_DIR/build_network_shp.py" \
  --net-dir "$NET_DIR" \
  --out-dir "$WORK_DIR/network"

echo "[3/5] Filtering & converting Porto trajectories to WKT..."
run_py "$SCRIPT_DIR/prepare_trips.py" \
  --input-csv "$INPUT_CSV" \
  --out-dir "$WORK_DIR" \
  --max-trips "$MAX_TRIPS"

echo "[4/5] Running UBODT generation + FMM map matching..."
bash "$SCRIPT_DIR/run_fmm.sh" "$WORK_DIR"

echo "[5/5] Converting FMM output to MulT-TTE format..."
run_py "$SCRIPT_DIR/build_mult_tte.py" \
  --meta-csv "$WORK_DIR/trips_meta.csv" \
  --matched-glob "$WORK_DIR/matched/matched_*.csv" \
  --edges-pkl "$NET_DIR/porto_edges_new_simplify.pkl" \
  --nodes-pkl "$NET_DIR/porto_nodes_new.pkl" \
  --net-dir "$NET_DIR" \
  --out-dir "$OUT_DIR"

echo "Done! MulT-TTE dataset ready at: $OUT_DIR"
