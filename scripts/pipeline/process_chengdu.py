"""Prepare Chengdu-UniTE for FMM (MulT-TTE) + Barefoot (ProbETA) and export all 4 models."""
import argparse
import csv
import datetime
import json
import os
import pickle
import re
import shutil
import subprocess
from typing import Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import shapefile
from pyproj import Transformer

from common import validate_and_dedup_gps, write_fmm_shapefile
from export_models import RawTrip, export_all_models_for_city

LON_MIN, LON_MAX = 103.9746, 104.1670
LAT_MIN, LAT_MAX = 30.5930, 30.7500
UTM_EPSG = 32648
TZ_OFFSET_S = 8 * 3600  # chengdu.h5 timestamps are UTC; +8h = Chengdu local time

# Local-time chronological cutoffs (~69% train, ~10% val, ~21% test)
VAL_START_LOCAL_TS = int(datetime.datetime(2018, 10, 8, 0, 0, 0, tzinfo=datetime.timezone.utc).timestamp())
TEST_START_LOCAL_TS = int(datetime.datetime(2018, 10, 9, 0, 0, 0, tzinfo=datetime.timezone.utc).timestamp())


def _parse_maxspeed(raw: str) -> str:
    if not raw:
        return ""
    m = re.search(r"(\d+(?:\.\d+)?)", str(raw))
    return m.group(1) if m else ""


def build_chengdu_networks(src_net_dir: str, fmm_net_dir: str, bf_net_dir: str) -> Tuple[str, str]:
    os.makedirs(fmm_net_dir, exist_ok=True)
    os.makedirs(bf_net_dir, exist_ok=True)

    epkl_src = os.path.join(src_net_dir, "chengdu_edges_new_simplify.pkl")
    npkl_src = os.path.join(src_net_dir, "chengdu_nodes_new.pkl")
    edges_pkl = os.path.join(fmm_net_dir, "edges.pkl")
    nodes_pkl = os.path.join(fmm_net_dir, "nodes.pkl")
    shutil.copy2(epkl_src, edges_pkl)
    shutil.copy2(npkl_src, nodes_pkl)

    shp_reader = shapefile.Reader(
        shp=os.path.join(src_net_dir, "edges.shp"),
        shx=os.path.join(src_net_dir, "edges.shx"),
    )
    with open(os.path.join(src_net_dir, "edges.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(shp_reader) == len(rows)

    tsv_path = os.path.join(bf_net_dir, "edges.tsv")
    fmm_edges = []
    with open(tsv_path, "w", encoding="utf-8") as ftsv:
        for idx, (shape, row) in enumerate(zip(shp_reader.shapes(), rows)):
            fid = int(row["fid"])
            assert fid == idx
            u = int(row["u"])
            v = int(row["v"])
            length_m = float(row["length"]) if row["length"] else 1.0
            hw = str(row.get("highway") or "")
            oneway = 1 if str(row.get("oneway") or "").lower() in ("true", "1", "yes") else 0
            pts = [(float(p[0]), float(p[1])) for p in shape.points]
            fmm_edges.append((fid, u, v, length_m, hw, oneway, pts))
            wkt = "LINESTRING (" + ", ".join(f"{lon:.7f} {lat:.7f}" for lon, lat in pts) + ")"
            ms = _parse_maxspeed(row.get("maxspeed", ""))
            ftsv.write(f"{fid}\t{u}\t{v}\t{length_m:.3f}\t{hw}\t{ms}\t{wkt}\n")

    n_written = write_fmm_shapefile(fmm_edges, fmm_net_dir, UTM_EPSG)
    print(f"[Chengdu] Built FMM shapefile ({n_written} edges, EPSG:{UTM_EPSG}) and Barefoot TSV")
    return edges_pkl, nodes_pkl


def iter_chengdu_trips(
    h5_path: str,
    keep_ids: Optional[set] = None,
) -> Iterator[RawTrip]:
    """Stream trips from Chengdu-UniTE HDF5 grouped cleanly in numpy without high RSS."""
    with pd.HDFStore(h5_path, "r") as store:
        ti = store["/trip_info"]
        drivers_raw = ti["driver"].to_numpy(dtype=np.int64)
        uniq_drv, drv_inv = np.unique(drivers_raw, return_inverse=True)
        assert len(uniq_drv) < 24000, f"Too many drivers for DeepTTE embedding: {len(uniq_drv)}"
        trip_ids = ti["trip"].to_numpy(dtype=np.int64)
        drv_map = {int(t): int(d) for t, d in zip(trip_ids, drv_inv)}

        trips_df = store["/trips"]
        t_trip = trips_df["trip"].to_numpy(dtype=np.int64)
        t_seq = trips_df["seq_i"].to_numpy(dtype=np.int64)
        t_tms = (trips_df["time"].astype("int64").to_numpy() // 10**9) + TZ_OFFSET_S
        t_lng = trips_df["lng"].to_numpy(dtype=np.float64)
        t_lat = trips_df["lat"].to_numpy(dtype=np.float64)
        del ti, trips_df

    # Trips are sorted by (trip, seq_i); verify and split by group boundaries
    if not np.all(t_trip[:-1] <= t_trip[1:]):
        order = np.lexsort((t_seq, t_trip))
        t_trip = t_trip[order]
        t_seq = t_seq[order]
        t_tms = t_tms[order]
        t_lng = t_lng[order]
        t_lat = t_lat[order]

    change_idx = np.flatnonzero(t_trip[1:] != t_trip[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [len(t_trip)]))

    for s, e in zip(starts, ends):
        rid = int(t_trip[s])
        if keep_ids is not None and rid not in keep_ids:
            continue
        tms_slice = t_tms[s:e]
        seq_slice = t_seq[s:e]
        if len(seq_slice) > 1 and np.any(seq_slice[1:] < seq_slice[:-1]):
            loc_ord = np.argsort(seq_slice, kind="mergesort")
            lons = t_lng[s:e][loc_ord].tolist()
            lats = t_lat[s:e][loc_ord].tolist()
            tms_abs = tms_slice[loc_ord].astype(np.float64)
        else:
            lons = t_lng[s:e].tolist()
            lats = t_lat[s:e].tolist()
            tms_abs = tms_slice.astype(np.float64)

        ts_start = int(tms_abs[0])
        duration_s = float(tms_abs[-1] - tms_abs[0])
        tms_rel = (tms_abs - tms_abs[0]).tolist()
        if ts_start >= TEST_START_LOCAL_TS:
            split = "test"
        elif ts_start >= VAL_START_LOCAL_TS:
            split = "val"
        else:
            split = "train"
        yield (rid, drv_map[rid], ts_start, lons, lats, tms_rel, duration_s, split)


def prepare_chunks(h5_path: str, work_dir: str, chunk_size: int = 150000) -> dict:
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
        f_wkt = open(os.path.join(wkt_dir, f"trips_{chunk_idx:03d}.csv"), "w", encoding="utf-8")
        f_wkt.write("id;geom\n")
        f_gps = open(os.path.join(gps_dir, f"trips_{chunk_idx:03d}.csv"), "w", encoding="utf-8")
        f_gps.write("id;pts\n")
        chunk_idx += 1
        in_chunk = 0

    open_next()
    f_pilot = open(os.path.join(bf_dir, "pilot_1k.csv"), "w", encoding="utf-8")
    f_pilot.write("id;pts\n")

    with open(os.path.join(fmm_dir, "trips_meta.csv"), "w", newline="", encoding="utf-8") as fmeta:
        mw = csv.writer(fmeta)
        mw.writerow(["row_id", "driver_id", "timestamp", "n_pts", "duration_s", "split"])

        for rid, drv, ts_start, lons, lats, tms_rel, dur_s, split in iter_chengdu_trips(h5_path):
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
            f_wkt.write(f"{rid};LINESTRING({coords_str})\n")

            pts_str = "|".join(
                f"{lon:.6f},{lat:.6f},{ts_start + tr:.1f}"
                for lon, lat, tr in zip(lons, lats, tms_rel)
            )
            f_gps.write(f"{rid};{pts_str}\n")
            if stats["kept"] < 1000:
                f_pilot.write(f"{rid};{pts_str}\n")

            mw.writerow([rid, drv, ts_start, len(lons), int(round(dur_s)), split])
            stats["kept"] += 1
            stats["splits"][split] += 1
            in_chunk += 1
            if in_chunk >= chunk_size:
                open_next()

    f_pilot.close()
    if f_wkt is not None:
        f_wkt.close()
    if f_gps is not None:
        f_gps.close()

    with open(os.path.join(fmm_dir, "prepare_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("[Chengdu] Prepare stats:", json.dumps(stats, indent=2))
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5-path", default="datasets/unprocessed_data/Chengdu-UniTE/chengdu.h5")
    parser.add_argument("--src-net", default="models/MulT-TTE/data/chengdu/network-chengdu")
    parser.add_argument("--work-dir", default="datasets/ready/Chengdu")
    parser.add_argument("--stage", choices=["prepare", "export", "all"], default="all")
    parser.add_argument("--bf-sigma", default="150")
    parser.add_argument("--bf-radius", default="500")
    parser.add_argument("--bf-max-dist", default="25000")
    args = parser.parse_args()

    fmm_dir = os.path.join(args.work_dir, "_fmm_work")
    bf_dir = os.path.join(args.work_dir, "_barefoot_work")
    edges_pkl = os.path.join(fmm_dir, "network", "edges.pkl")
    nodes_pkl = os.path.join(fmm_dir, "network", "nodes.pkl")

    if args.stage in ("prepare", "all"):
        edges_pkl, nodes_pkl = build_chengdu_networks(
            args.src_net, os.path.join(fmm_dir, "network"), os.path.join(bf_dir, "network")
        )
        raw_stats = prepare_chunks(args.h5_path, args.work_dir)
    else:
        with open(os.path.join(fmm_dir, "prepare_stats.json"), "r", encoding="utf-8") as f:
            raw_stats = json.load(f)

    if args.stage == "all":
        subprocess.run(["bash", "scripts/porto_fmm/run_fmm.sh", fmm_dir], check=True)
        subprocess.run(
            ["bash", "scripts/barefoot/run_barefoot.sh", bf_dir, "chengdu", args.bf_sigma, args.bf_radius, args.bf_max_dist],
            check=True,
        )

    if args.stage in ("export", "all"):
        export_all_models_for_city(
            city_name="Chengdu",
            out_city_dir=args.work_dir,
            fmm_matched_glob=os.path.join(fmm_dir, "matched", "matched_*.csv"),
            bf_matched_glob=os.path.join(bf_dir, "matched", "matched_*.csv"),
            edges_pkl=edges_pkl,
            nodes_pkl=nodes_pkl,
            trip_iter_fn=lambda keep_ids: iter_chengdu_trips(args.h5_path, keep_ids),
            raw_stats=raw_stats,
            extra_manifest={
                "utm_epsg": UTM_EPSG,
                "tz_offset_s": TZ_OFFSET_S,
                "split_cutoffs_local": {
                    "train": "< 2018-10-08 00:00:00 (+08:00)",
                    "val": "2018-10-08 (+08:00)",
                    "test": ">= 2018-10-09 00:00:00 (+08:00)",
                },
                "barefoot_params": {"sigma": args.bf_sigma, "radius": args.bf_radius, "max_distance": args.bf_max_dist},
            },
        )


if __name__ == "__main__":
    main()
