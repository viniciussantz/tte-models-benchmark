"""Prepare Harbin (DeepGTT) for FMM (MulT-TTE) + Barefoot (ProbETA) and export all 4 models."""
import argparse
import csv
import json
import os
import subprocess
from typing import Dict, Iterator, Optional, Tuple

import h5py
import numpy as np
from pyproj import Transformer

from common import gcj02_to_wgs84, validate_and_dedup_gps
from export_models import RawTrip, export_all_models_for_city

LON_MIN, LON_MAX = 126.49, 126.79
LAT_MIN, LAT_MAX = 45.64, 45.85
UTM_EPSG = 32652

DAY_SPLITS = [
    ("datasets/unprocessed_data/Harbin-DeepGTT/trips_150103.h5", "train", 0),
    ("datasets/unprocessed_data/Harbin-DeepGTT/trips_150104.h5", "train", 1000000),
    ("datasets/unprocessed_data/Harbin-DeepGTT/trips_150105.h5", "train", 2000000),
    ("datasets/unprocessed_data/Harbin-DeepGTT/trips_150106.h5", "val", 3000000),
    ("datasets/unprocessed_data/Harbin-DeepGTT/trips_150107.h5", "test", 4000000),
]


def _maybe_convert_coords(lons: np.ndarray, lats: np.ndarray, apply_gcj: bool):
    if not apply_gcj:
        return lons.astype(np.float64).tolist(), lats.astype(np.float64).tolist()
    out_lon, out_lat = [], []
    for lo, la in zip(lons, lats):
        wlo, wla = gcj02_to_wgs84(float(lo), float(la))
        out_lon.append(wlo)
        out_lat.append(wla)
    return out_lon, out_lat


def build_driver_map() -> Dict[int, int]:
    drv_map: Dict[int, int] = {}
    for h5_path, _split, _base in DAY_SPLITS:
        with h5py.File(h5_path, "r") as hf:
            n = int(hf["meta/ntrips"][()])
            for i in range(1, n + 1):
                d = int(hf[f"trip/{i}/devid"][()])
                if d not in drv_map:
                    drv_map[d] = len(drv_map) % 24000
    print(f"[Harbin] Unique devids observed: {len(drv_map)} (DeepTTE Attr vocab=24000)")
    return drv_map


def iter_harbin_trips(
    apply_gcj: bool,
    drv_map: Dict[int, int],
    keep_ids: Optional[set] = None,
) -> Iterator[RawTrip]:
    for h5_path, split, base_rid in DAY_SPLITS:
        with h5py.File(h5_path, "r") as hf:
            n = int(hf["meta/ntrips"][()])
            for i in range(1, n + 1):
                rid = base_rid + i
                if keep_ids is not None and rid not in keep_ids:
                    continue
                grp = hf[f"trip/{i}"]
                tms = grp["tms"][()].astype(np.float64)
                lons, lats = _maybe_convert_coords(grp["lon"][()], grp["lat"][()], apply_gcj)
                ts_start = int(round(tms[0]))
                duration_s = float(tms[-1] - tms[0])
                tms_rel = (tms - tms[0]).tolist()
                drv = drv_map[int(grp["devid"][()])]
                yield (rid, drv, ts_start, lons, lats, tms_rel, duration_s, split)


def prepare_chunks(work_dir: str, apply_gcj: bool, drv_map: Dict[int, int], chunk_size: int = 150000) -> dict:
    fmm_dir = os.path.join(work_dir, "_fmm_work")
    bf_dir = os.path.join(work_dir, "_barefoot_work")
    wkt_dir = os.path.join(fmm_dir, "wkt_chunks")
    gps_dir = os.path.join(bf_dir, "gps_chunks")
    os.makedirs(wkt_dir, exist_ok=True)
    os.makedirs(gps_dir, exist_ok=True)

    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{UTM_EPSG}", always_xy=True)

    stats = {
        "total_rows": 0,
        "dropped_short": 0,
        "dropped_duration": 0,
        "dropped_oob": 0,
        "dropped_speed_jump": 0,
        "dropped_stationary": 0,
        "kept": 0,
        "splits": {"train": 0, "val": 0, "test": 0},
        "apply_gcj02_to_wgs84": apply_gcj,
    }

    chunk_idx = 0
    in_chunk = 0
    f_wkt = None
    f_gps = None

    def open_next():
        nonlocal chunk_idx, in_chunk, f_wkt, f_gps
        if f_wkt is not None:
            f_wkt.close()
        if f_gps is not None:
            f_gps.close()
        f_wkt = open(os.path.join(wkt_dir, f"trips_{chunk_idx:03d}.csv"), "w", encoding="utf-8", buffering=1024 * 1024)
        f_wkt.write("id;geom\n")
        f_gps = open(os.path.join(gps_dir, f"trips_{chunk_idx:03d}.csv"), "w", encoding="utf-8", buffering=1024 * 1024)
        f_gps.write("id;pts\n")
        chunk_idx += 1
        in_chunk = 0

    open_next()
    f_pilot_wkt = open(os.path.join(fmm_dir, "pilot_1k.csv"), "w", encoding="utf-8")
    f_pilot_wkt.write("id;geom\n")
    f_pilot_gps = open(os.path.join(bf_dir, "pilot_1k.csv"), "w", encoding="utf-8")
    f_pilot_gps.write("id;pts\n")

    with open(os.path.join(fmm_dir, "trips_meta.csv"), "w", newline="", encoding="utf-8", buffering=1024 * 1024) as fmeta:
        mw = csv.writer(fmeta)
        mw.writerow(["row_id", "driver_id", "timestamp", "n_pts", "duration_s", "split"])
        for rid, drv, ts_start, lons, lats, tms_rel, dur_s, split in iter_harbin_trips(apply_gcj, drv_map):
            stats["total_rows"] += 1
            dedup, err = validate_and_dedup_gps(
                lons, lats, tms_rel,
                LON_MIN, LON_MAX, LAT_MIN, LAT_MAX,
                min_pts=4, min_dur_s=60.0, max_dur_s=7200.0, max_speed_mps=50.0,
            )
            if dedup is None:
                stats[f"dropped_{err}"] += 1
                continue

            xs, ys = transformer.transform([p[0] for p in dedup], [p[1] for p in dedup])
            coords_str = ",".join(f"{x:.2f} {y:.2f}" for x, y in zip(xs, ys))
            wkt_line = f"{rid};LINESTRING({coords_str})\n"
            f_wkt.write(wkt_line)

            pts_str = "|".join(
                f"{lon:.6f},{lat:.6f},{ts_start + tr:.1f}"
                for lon, lat, tr in zip(lons, lats, tms_rel)
            )
            gps_line = f"{rid};{pts_str}\n"
            f_gps.write(gps_line)

            if stats["kept"] < 1000:
                f_pilot_wkt.write(wkt_line)
                f_pilot_gps.write(gps_line)

            mw.writerow([rid, drv, ts_start, len(lons), int(round(dur_s)), split])
            stats["kept"] += 1
            stats["splits"][split] += 1
            in_chunk += 1
            if in_chunk >= chunk_size:
                open_next()
            if stats["total_rows"] % 250000 == 0:
                print(f"[Harbin] Processed {stats['total_rows']} rows, kept {stats['kept']}...")

    f_pilot_wkt.close()
    f_pilot_gps.close()
    if f_wkt is not None:
        f_wkt.close()
    if f_gps is not None:
        f_gps.close()
    last_wkt = os.path.join(wkt_dir, f"trips_{chunk_idx - 1:03d}.csv")
    last_gps = os.path.join(gps_dir, f"trips_{chunk_idx - 1:03d}.csv")
    if in_chunk == 0:
        for p in (last_wkt, last_gps):
            if os.path.exists(p):
                os.remove(p)

    with open(os.path.join(fmm_dir, "prepare_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("[Harbin] Prepare stats:", json.dumps(stats, indent=2))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="datasets/ready/Harbin")
    parser.add_argument("--stage", choices=["prepare", "export", "all"], default="all")
    parser.add_argument("--bf-sigma", default="200")
    parser.add_argument("--bf-radius", default="50")
    parser.add_argument("--bf-max-dist", default="15000")
    args = parser.parse_args()

    fmm_dir = os.path.join(args.work_dir, "_fmm_work")
    bf_dir = os.path.join(args.work_dir, "_barefoot_work")
    edges_pkl = os.path.join(fmm_dir, "network", "edges.pkl")
    nodes_pkl = os.path.join(fmm_dir, "network", "nodes.pkl")

    with open(os.path.join(fmm_dir, "network", "network_stats.json"), "r", encoding="utf-8") as f:
        net_stats = json.load(f)
    apply_gcj = net_stats["detected_datum"] == "GCJ-02"
    drv_map = build_driver_map()

    if args.stage in ("prepare", "all"):
        raw_stats = prepare_chunks(args.work_dir, apply_gcj, drv_map)
    else:
        with open(os.path.join(fmm_dir, "prepare_stats.json"), "r", encoding="utf-8") as f:
            raw_stats = json.load(f)

    if args.stage == "all":
        subprocess.run(["bash", "scripts/porto_fmm/run_fmm.sh", fmm_dir], check=True)
        subprocess.run(
            ["bash", "scripts/barefoot/run_barefoot.sh", bf_dir, "harbin", args.bf_sigma, args.bf_radius, args.bf_max_dist],
            check=True,
        )

    if args.stage in ("export", "all"):
        export_all_models_for_city(
            city_name="Harbin",
            out_city_dir=args.work_dir,
            fmm_matched_glob=os.path.join(fmm_dir, "matched", "matched_*.csv"),
            bf_matched_glob=os.path.join(bf_dir, "matched", "matched_*.csv"),
            edges_pkl=edges_pkl,
            nodes_pkl=nodes_pkl,
            trip_iter_fn=lambda keep_ids: iter_harbin_trips(apply_gcj, drv_map, keep_ids),
            raw_stats=raw_stats,
            extra_manifest={
                "utm_epsg": UTM_EPSG,
                "tz_offset_s": 0,
                "datum_check": net_stats,
                "n_drivers_raw": len(drv_map),
                "split_days": {"train": "150103..150105", "val": "150106", "test": "150107"},
                "barefoot_params": {"sigma": args.bf_sigma, "radius": args.bf_radius, "max_distance": args.bf_max_dist},
            },
        )


if __name__ == "__main__":
    main()
