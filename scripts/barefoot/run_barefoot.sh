#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${1:?Usage: run_barefoot.sh <barefoot_work_dir> <city_name> [sigma] [radius] [max_distance]}"
CITY="${2:?Usage: run_barefoot.sh <barefoot_work_dir> <city_name> [sigma] [radius] [max_distance]}"
SIGMA="${3:-200}"
RADIUS="${4:-50}"
MAX_DIST="${5:-15000}"
THREADS="${THREADS:-$(nproc)}"

ABS_WORK="$(realpath "$WORK_DIR")"
mkdir -p "$ABS_WORK/matched"

BFMAP="/work/network/${CITY}.bfmap"
if [ ! -f "$ABS_WORK/network/${CITY}.bfmap" ]; then
  echo "Building $BFMAP..."
  docker run --rm --user "$(id -u):$(id -g)" \
    -v "$ABS_WORK:/work" \
    barefoot-matcher:latest \
    java -Xmx4g -cp /app/barefoot-matcher.jar \
      com.bmwcarit.barefoot.cli.BuildBfmap \
      /work/network/edges.tsv /app/road-types.json "$BFMAP"
fi

for chunk in "$ABS_WORK"/gps_chunks/trips_*.csv; do
  base="$(basename "$chunk")"
  out="$ABS_WORK/matched/matched_${base#trips_}"
  if [ -f "$out" ]; then
    echo "Skipping existing $out"
    continue
  fi
  rm -f "${out}.tmp"
  echo "Barefoot matching $base (sigma=$SIGMA, radius=$RADIUS, max_dist=$MAX_DIST)..."
  docker run --rm --user "$(id -u):$(id -g)" \
    -v "$ABS_WORK:/work" \
    barefoot-matcher:latest \
    java -Xmx4g -Duser.language=en -Duser.country=US -cp /app/barefoot-matcher.jar \
      com.bmwcarit.barefoot.cli.BatchMatch \
      --bfmap "$BFMAP" \
      --input "/work/gps_chunks/$base" \
      --output "/work/matched/matched_${base#trips_}.tmp" \
      --sigma "$SIGMA" \
      --lambda 0.0 \
      --radius "$RADIUS" \
      --max-distance "$MAX_DIST" \
      --min-interval 1000 \
      --min-distance 0 \
      --shorten-turns true \
      --dedup-delta 10.0 \
      --threads "$THREADS" \
      --batch-size 2000
  mv "${out}.tmp" "$out"
done
