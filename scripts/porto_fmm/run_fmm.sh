#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${1:-datasets/ready/Porto/_fmm_work}"
ABS_WORK="$(realpath "$WORK_DIR")"
mkdir -p "$ABS_WORK/matched"

if [ ! -f "$ABS_WORK/ubodt.txt" ]; then
  echo "Generating UBODT (delta=3000m)..."
  docker run --rm --user "$(id -u):$(id -g)" \
    -v "$ABS_WORK:/work" \
    porto-fmm:latest \
    ubodt_gen \
      --network /work/network/edges.shp \
      --network_id fid --source u --target v \
      --delta 3000 \
      --output /work/ubodt.txt \
      --use_omp
fi

for chunk in "$ABS_WORK"/wkt_chunks/trips_*.csv; do
  base="$(basename "$chunk")"
  out="$ABS_WORK/matched/matched_${base#trips_}"
  if [ -f "$out" ]; then
    echo "Skipping existing $out"
    continue
  fi
  rm -f "${out}.tmp"
  echo "Matching $base -> $(basename "$out")..."
  docker run --rm --user "$(id -u):$(id -g)" \
    -v "$ABS_WORK:/work" \
    porto-fmm:latest \
    fmm \
      --ubodt /work/ubodt.txt \
      --network /work/network/edges.shp \
      --network_id fid --source u --target v \
      --gps "/work/wkt_chunks/$base" \
      --gps_id id --gps_geom geom \
      -k 8 -r 300 -e 50 \
      --use_omp -s 50000 \
      --output "/work/matched/matched_${base#trips_}.tmp" \
      --output_fields opath,cpath,tpath,offset,spdist,length
  mv "${out}.tmp" "$out"
done
