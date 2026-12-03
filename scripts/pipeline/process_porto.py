"""Prepare Porto Barefoot inputs (reusing existing FMM chunks/network) and export all 4 models."""
import argparse
import csv
import json
import os
import subprocess
from typing import Dict, Iterator, Optional, Tuple

import shapefile

from export_models import RawTrip, export_all_models_for_city

csv.field_size_limit(10**8)


def build_porto_barefoot_network(src_net_dir: str, bf_net_dir: str) -> None:
    os.makedirs(bf_net_dir, exist_ok=True)
    reader = shapefile.Reader(
        shp=os.path.join(src_net_dir, "edges.shp"),
        shx=os.path.join(src_net_dir, "edges.shx"),
    )
    with open(os.path.join(src_net_dir, "edges.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(reader) == len(rows)

    tsv_path = os.path.join(bf_net_dir, "edges.tsv")
    with open(tsv_path, "w", encoding="utf-8") as fout:
        for idx, (shape, row) in enumerate(zip(reader.shapes(), rows)):
            fid = int(row["fid"])
            assert fid == idx
            u = int(row["u"])
            v = int(row["v"])
            length_m = float(row["length"]) if row["length"] else 1.0
            hw = str(row.get("highway") or "")
            wkt = "LINESTRING (" + ", ".join(f"{p[0]:.7f} {p[1]:.7f}" for p in shape.points) + ")"
            fout.write(f"{fid}\t{u}\t{v}\t{length_m:.3f}\t{hw}\t\t{wkt}\n")
    print(f"[Porto] Wrote {len(rows)} edges to {tsv_path}")


def load_porto_meta(meta_csv: str) -> Tuple[Dict[int, Tuple[int, int, float, str]], Dict[str, int]]:
    meta: Dict[int, Tuple[int, int, float, str]] = {}
    taxi_map: Dict[str, int] = {}
    with open(meta_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rid = int(row["row_id"])
            tid = row["taxi_id"]
            if tid not in taxi_map:
                taxi_map[tid] = len(taxi_map)
            meta[rid] = (taxi_map[tid], int(row["timestamp"]), float(row["duration_s"]), row["split"])
    return meta, taxi_map


def prepare_barefoot_chunks(
    input_csv: str,
    meta: Dict[int, Tuple[int, int, float, str]],
    bf_dir: str,
    chunk_size: int = 150000,
) -> None:
    gps_dir = os.path.join(bf_dir, "gps_chunks")
    os.makedirs(gps_dir, exist_ok=True)

    chunk_idx = 0
    in_chunk = 0
    f_gps = None

    def open_next():
        nonlocal chunk_idx, in_chunk, f_gps
        if f_gps is not None:
            f_gps.close()
        f_gps = open(os.path.join(gps_dir, f"trips_{chunk_idx:03d}.csv"), "w", encoding="utf-8", buffering=1024 * 1024)
        f_gps.write("id;pts\n")
        chunk_idx += 1
        in_chunk = 0

    open_next()
    f_pilot = open(os.path.join(bf_dir, "pilot_1k.csv"), "w", encoding="utf-8")
    f_pilot.write("id;pts\n")
    kept = 0

    with open(input_csv, "r", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        for row_id, row in enumerate(reader):
            if row_id not in meta:
                continue
            _, ts_start, _, _ = meta[row_id]
            poly = json.loads(row["POLYLINE"])
            pts_str = "|".join(
                f"{p[0]:.6f},{p[1]:.6f},{ts_start + i * 15.0:.1f}"
                for i, p in enumerate(poly)
            )
            f_gps.write(f"{row_id};{pts_str}\n")
            if kept < 1000:
                f_pilot.write(f"{row_id};{pts_str}\n")
            kept += 1
            in_chunk += 1
            if in_chunk >= chunk_size:
                open_next()

    f_pilot.close()
    if f_gps is not None:
        f_gps.close()
    last_path = os.path.join(gps_dir, f"trips_{chunk_idx - 1:03d}.csv")
    if in_chunk == 0 and os.path.exists(last_path):
        os.remove(last_path)
    print(f"[Porto] Wrote {kept} Barefoot trajectories across {chunk_idx} chunks")


def iter_porto_trips(
    input_csv: str,
    meta: Dict[int, Tuple[int, int, float, str]],
    keep_ids: Optional[set] = None,
) -> Iterator[RawTrip]:
    with open(input_csv, "r", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        for row_id, row in enumerate(reader):
            if row_id not in meta:
                continue
            if keep_ids is not None and row_id not in keep_ids:
                continue
            drv, ts_start, dur_s, split = meta[row_id]
            poly = json.loads(row["POLYLINE"])
            lons = [float(p[0]) for p in poly]
            lats = [float(p[1]) for p in poly]
            tms_rel = [i * 15.0 for i in range(len(poly))]
            yield (row_id, drv, ts_start, lons, lats, tms_rel, dur_s, split)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", default="datasets/unprocessed_data/Porto/train.csv")
    parser.add_argument("--src-net", default="models/MulT-TTE/data/porto/network-porto")
    parser.add_argument("--work-dir", default="datasets/ready/Porto")
    parser.add_argument("--stage", choices=["prepare", "export", "all"], default="all")
    parser.add_argument("--bf-sigma", default="200")
    parser.add_argument("--bf-radius", default="50")
    parser.add_argument("--bf-max-dist", default="15000")
    args = parser.parse_args()

    fmm_dir = os.path.join(args.work_dir, "_fmm_work")
    bf_dir = os.path.join(args.work_dir, "_barefoot_work")
    edges_pkl = os.path.join(args.src_net, "porto_edges_new_simplify.pkl")
    nodes_pkl = os.path.join(args.src_net, "porto_nodes_new.pkl")

    meta, taxi_map = load_porto_meta(os.path.join(fmm_dir, "trips_meta.csv"))
    print(f"[Porto] Loaded {len(meta)} pre-filtered trips, {len(taxi_map)} unique taxis")

    if args.stage in ("prepare", "all"):
        build_porto_barefoot_network(args.src_net, os.path.join(bf_dir, "network"))
        prepare_barefoot_chunks(args.input_csv, meta, bf_dir)

    if args.stage == "all":
        subprocess.run(["bash", "scripts/porto_fmm/run_fmm.sh", fmm_dir], check=True)
        subprocess.run(
            ["bash", "scripts/barefoot/run_barefoot.sh", bf_dir, "porto", args.bf_sigma, args.bf_radius, args.bf_max_dist],
            check=True,
        )

    if args.stage in ("export", "all"):
        with open(os.path.join(fmm_dir, "prepare_stats.json"), "r", encoding="utf-8") as f:
            raw_stats = json.load(f)
        export_all_models_for_city(
            city_name="Porto",
            out_city_dir=args.work_dir,
            fmm_matched_glob=os.path.join(fmm_dir, "matched", "matched_*.csv"),
            bf_matched_glob=os.path.join(bf_dir, "matched", "matched_*.csv"),
            edges_pkl=edges_pkl,
            nodes_pkl=nodes_pkl,
            trip_iter_fn=lambda keep_ids: iter_porto_trips(args.input_csv, meta, keep_ids),
            raw_stats=raw_stats,
            extra_manifest={
                "utm_epsg": 32629,
                "tz_offset_s": 0,
                "n_taxis": len(taxi_map),
                "split_cutoffs_utc": {
                    "train": "< 2014-04-01",
                    "val": "2014-04",
                    "test": ">= 2014-05-01",
                },
                "barefoot_params": {"sigma": args.bf_sigma, "radius": args.bf_radius, "max_distance": args.bf_max_dist},
            },
        )


if __name__ == "__main__":
    main()
