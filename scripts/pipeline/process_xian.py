"""Prepare Xi'an (JGRM) for FMM (MulT-TTE) + Barefoot (ProbETA) and export all 4 models."""
import argparse
import csv
import datetime
import gc
import json
import os
import pickle
import re
import subprocess
from collections import defaultdict
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from pyproj import Transformer

from common import validate_and_dedup_gps, write_fmm_shapefile
from export_models import RawTrip, export_all_models_for_city

XA_DIR = "datasets/unprocessed_data/Xian-JGRM"
TRAIN_PKL = os.path.join(XA_DIR, "xian_1101_1115_data_sample10w.pkl")
EVAL_PKL = os.path.join(XA_DIR, "xian_1101_1115_data_seq_evaluation.pkl")
UTM_EPSG = 32649

# list_columns order in Fortran-ordered object block (verified in reports/fase0/xa_*.json)
KEEP_LIST_COLS = {2: "tm_list", 8: "lat_list", 9: "lng_list"}


class SelectiveListUnpickler(pickle._Unpickler):
    """Stream pandas 1.x Fortran-ordered list columns, discarding unused list columns in-place."""

    dispatch = pickle._Unpickler.dispatch.copy()

    def __init__(self, fh, n_rows: int) -> None:
        super().__init__(fh)
        self.n_rows = n_rows
        self.list_idx = 0
        self.kept: Dict[str, List[list]] = {name: [] for name in KEEP_LIST_COLS.values()}

    def load_appends(self) -> None:
        items = self.pop_mark()
        target = self.stack[-1]
        if (
            len(items) >= 100
            and type(target) is list
            and any(isinstance(x, (list, tuple)) for x in items)
        ):
            replaced = []
            for item in items:
                if isinstance(item, (list, tuple)):
                    col_idx = self.list_idx // self.n_rows
                    col_name = KEEP_LIST_COLS.get(col_idx)
                    if col_name is not None:
                        self.kept[col_name].append(list(item))
                    if type(item) is list:
                        item.clear()
                    replaced.append(None)
                    self.list_idx += 1
                else:
                    replaced.append(item)
            target.extend(replaced)
            return
        target.extend(items)


SelectiveListUnpickler.dispatch[pickle.APPENDS[0]] = SelectiveListUnpickler.load_appends


def load_xian_pickle_slim(path: str, expected_rows: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load only tid, start_time, total_time, flag, gps_length, tm_list, lat_list, lng_list."""
    with open(path, "rb") as fh:
        up = SelectiveListUnpickler(fh, n_rows=expected_rows)
        df = up.load()
    assert len(df) == expected_rows, f"Expected {expected_rows} rows, got {len(df)}"
    assert up.list_idx == expected_rows * 12, f"Expected {expected_rows * 12} lists, got {up.list_idx}"

    tids = df["tid"].to_numpy()
    flags = df["flag"].to_numpy(dtype=np.int64)
    gps_len = df["gps_length"].to_numpy(dtype=np.int64)
    del df
    gc.collect()

    tm_list = up.kept["tm_list"]
    lat_list = up.kept["lat_list"]
    lng_list = up.kept["lng_list"]
    assert len(tm_list[0]) == int(gps_len[0]) and len(tm_list[-1]) == int(gps_len[-1])
    assert len(lat_list[0]) == int(gps_len[0]) and len(lng_list[0]) == int(gps_len[0])
    return tids, flags, gps_len, {"tm": tm_list, "lat": lat_list, "lng": lng_list}


def build_xian_networks(xa_dir: str, fmm_net_dir: str, bf_net_dir: str) -> Tuple[str, str, Tuple[float, float, float, float]]:
    os.makedirs(fmm_net_dir, exist_ok=True)
    os.makedirs(bf_net_dir, exist_ok=True)

    feat_map = {}
    with open(os.path.join(xa_dir, "edge_features.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            feat_map[int(row["fid"])] = row

    coord_to_nid: Dict[Tuple[float, float], int] = {}
    node_deg: Dict[int, int] = defaultdict(int)
    node_coords: Dict[int, Tuple[float, float]] = {}

    def get_nid(lon: float, lat: float) -> int:
        key = (round(lon, 6), round(lat, 6))
        if key not in coord_to_nid:
            nid = len(coord_to_nid)
            coord_to_nid[key] = nid
            node_coords[nid] = key
        return coord_to_nid[key]

    edgeinfo = {}
    fmm_edges = []
    lons_all, lats_all = [], []

    tsv_path = os.path.join(bf_net_dir, "edges.tsv")
    with open(os.path.join(xa_dir, "edge_geometry.csv"), newline="", encoding="utf-8") as fgeom, open(
        tsv_path, "w", encoding="utf-8"
    ) as ftsv:
        for row in csv.DictReader(fgeom):
            fid = int(row["fid"])
            coords = [(float(x), float(y)) for x, y in re.findall(r"([0-9.\-]+)\s+([0-9.\-]+)", row["geometry"])]
            assert len(coords) >= 2
            for lo, la in coords:
                lons_all.append(lo)
                lats_all.append(la)
            u = get_nid(coords[0][0], coords[0][1])
            v = get_nid(coords[-1][0], coords[-1][1])
            node_deg[u] += 1
            node_deg[v] += 1

            feat = feat_map[fid]
            hw = str(feat.get("highway") or "unclassified").strip()
            length_m = float(feat["length"])
            oneway = int(feat.get("oneway") or 0)
            edgeinfo[fid] = [hw, length_m, str(u), str(v)]
            fmm_edges.append((fid, u, v, length_m, hw, oneway, coords))
            wkt = "LINESTRING (" + ", ".join(f"{lo:.7f} {la:.7f}" for lo, la in coords) + ")"
            ftsv.write(f"{fid}\t{u}\t{v}\t{length_m:.3f}\t{hw}\t\t{wkt}\n")

    nodeinfo = {str(nid): (xy[0], xy[1], float(node_deg[nid])) for nid, xy in node_coords.items()}
    edges_pkl = os.path.join(fmm_net_dir, "edges.pkl")
    nodes_pkl = os.path.join(fmm_net_dir, "nodes.pkl")
    with open(edges_pkl, "wb") as f:
        pickle.dump(edgeinfo, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(nodes_pkl, "wb") as f:
        pickle.dump(nodeinfo, f, protocol=pickle.HIGHEST_PROTOCOL)

    n_written = write_fmm_shapefile(fmm_edges, fmm_net_dir, UTM_EPSG)
    bbox = (min(lons_all) - 0.005, max(lons_all) + 0.005, min(lats_all) - 0.005, max(lats_all) + 0.005)
    print(f"[Xian] Built network: {n_written} edges, {len(nodeinfo)} nodes, bbox={bbox}")
    return edges_pkl, nodes_pkl, bbox


def detect_xian_tz_offset(tm_lists: List[list]) -> int:
    """Detect whether Xi'an epoch timestamps are UTC (+28800 for CST) or already local-as-UTC (0)."""
    hrs = np.zeros(24, dtype=np.int64)
    for tm in tm_lists[:20000]:
        h = datetime.datetime.fromtimestamp(float(tm[0]), tz=datetime.timezone.utc).hour
        hrs[h] += 1
    # Nighttime trough (02:00..05:00 local) vs (18:00..21:00 UTC)
    utc_night = int(hrs[2:6].sum())
    cst_night = int(hrs[18:22].sum())
    tz_offset = 8 * 3600 if cst_night < utc_night else 0
    print(f"[Xian] Hour histogram={dict(enumerate(hrs.tolist()))} -> utc_night={utc_night}, cst_night={cst_night} => tz_offset_s={tz_offset}")
    return tz_offset


def iter_xian_trips(
    tz_offset_s: int,
    keep_ids: Optional[set] = None,
) -> Iterator[RawTrip]:
    seen_tids = set()
    sources = [
        (TRAIN_PKL, 100000, 0, False),
        (EVAL_PKL, 58066, 100000, True),
    ]
    for pkl_path, exp_rows, base_rid, is_eval in sources:
        tids, flags, _gl, lists = load_xian_pickle_slim(pkl_path, exp_rows)
        for i in range(exp_rows):
            tid = str(tids[i])
            if tid in seen_tids:
                continue
            seen_tids.add(tid)
            rid = base_rid + i
            if keep_ids is not None and rid not in keep_ids:
                continue
            flag = int(flags[i])
            if is_eval:
                split = "test"
            elif flag == 13:
                split = "val"
            else:
                split = "train"
            tms = lists["tm"][i]
            lats = lists["lat"][i]
            lngs = lists["lng"][i]
            t0 = float(tms[0]) + tz_offset_s
            ts_start = int(round(t0))
            duration_s = float(tms[-1] - tms[0])
            tms_rel = [float(t - tms[0]) for t in tms]
            yield (rid, 0, ts_start, [float(x) for x in lngs], [float(x) for x in lats], tms_rel, duration_s, split)
        del tids, flags, lists
        gc.collect()


def prepare_chunks(work_dir: str, bbox: Tuple[float, float, float, float]) -> Tuple[dict, int]:
    fmm_dir = os.path.join(work_dir, "_fmm_work")
    bf_dir = os.path.join(work_dir, "_barefoot_work")
    wkt_dir = os.path.join(fmm_dir, "wkt_chunks")
    gps_dir = os.path.join(bf_dir, "gps_chunks")
    os.makedirs(wkt_dir, exist_ok=True)
    os.makedirs(gps_dir, exist_ok=True)

    # Peek sample10w once for timezone detection
    _, _, _, sample_lists = load_xian_pickle_slim(TRAIN_PKL, 100000)
    tz_offset_s = detect_xian_tz_offset(sample_lists["tm"])
    del sample_lists
    gc.collect()

    lon_min, lon_max, lat_min, lat_max = bbox
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{UTM_EPSG}", always_xy=True)

    stats = {
        "total_unique_rows": 0,
        "dropped_short": 0,
        "dropped_duration": 0,
        "dropped_oob": 0,
        "dropped_speed_jump": 0,
        "dropped_stationary": 0,
        "kept": 0,
        "splits": {"train": 0, "val": 0, "test": 0},
        "tz_offset_s": tz_offset_s,
        "bbox": list(bbox),
    }

    f_wkt = open(os.path.join(wkt_dir, "trips_000.csv"), "w", encoding="utf-8")
    f_wkt.write("id;geom\n")
    f_gps = open(os.path.join(gps_dir, "trips_000.csv"), "w", encoding="utf-8")
    f_gps.write("id;pts\n")
    f_pilot = open(os.path.join(bf_dir, "pilot_1k.csv"), "w", encoding="utf-8")
    f_pilot.write("id;pts\n")

    with open(os.path.join(fmm_dir, "trips_meta.csv"), "w", newline="", encoding="utf-8") as fmeta:
        mw = csv.writer(fmeta)
        mw.writerow(["row_id", "driver_id", "timestamp", "n_pts", "duration_s", "split"])
        for rid, drv, ts_start, lons, lats, tms_rel, dur_s, split in iter_xian_trips(tz_offset_s):
            stats["total_unique_rows"] += 1
            dedup, err = validate_and_dedup_gps(
                lons, lats, tms_rel,
                lon_min, lon_max, lat_min, lat_max,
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

    f_wkt.close()
    f_gps.close()
    f_pilot.close()
    with open(os.path.join(fmm_dir, "prepare_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("[Xian] Prepare stats:", json.dumps(stats, indent=2))
    return stats, tz_offset_s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="datasets/ready/Xian")
    parser.add_argument("--stage", choices=["prepare", "export", "all"], default="all")
    parser.add_argument("--bf-sigma", default="200")
    parser.add_argument("--bf-radius", default="50")
    parser.add_argument("--bf-max-dist", default="15000")
    args = parser.parse_args()

    fmm_dir = os.path.join(args.work_dir, "_fmm_work")
    bf_dir = os.path.join(args.work_dir, "_barefoot_work")
    edges_pkl = os.path.join(fmm_dir, "network", "edges.pkl")
    nodes_pkl = os.path.join(fmm_dir, "network", "nodes.pkl")

    if args.stage in ("prepare", "all"):
        edges_pkl, nodes_pkl, bbox = build_xian_networks(
            XA_DIR, os.path.join(fmm_dir, "network"), os.path.join(bf_dir, "network")
        )
        raw_stats, tz_offset_s = prepare_chunks(args.work_dir, bbox)
    else:
        with open(os.path.join(fmm_dir, "prepare_stats.json"), "r", encoding="utf-8") as f:
            raw_stats = json.load(f)
        tz_offset_s = int(raw_stats["tz_offset_s"])

    if args.stage == "all":
        subprocess.run(["bash", "scripts/porto_fmm/run_fmm.sh", fmm_dir], check=True)
        subprocess.run(
            ["bash", "scripts/barefoot/run_barefoot.sh", bf_dir, "xian", args.bf_sigma, args.bf_radius, args.bf_max_dist],
            check=True,
        )

    if args.stage in ("export", "all"):
        export_all_models_for_city(
            city_name="Xian",
            out_city_dir=args.work_dir,
            fmm_matched_glob=os.path.join(fmm_dir, "matched", "matched_*.csv"),
            bf_matched_glob=os.path.join(bf_dir, "matched", "matched_*.csv"),
            edges_pkl=edges_pkl,
            nodes_pkl=nodes_pkl,
            trip_iter_fn=lambda keep_ids: iter_xian_trips(tz_offset_s, keep_ids),
            raw_stats=raw_stats,
            extra_manifest={
                "utm_epsg": UTM_EPSG,
                "tz_offset_s": tz_offset_s,
                "split_rule": "flag<=12 train, flag==13 val, seq_evaluation flag==15 test (dedup tid)",
                "barefoot_params": {"sigma": args.bf_sigma, "radius": args.bf_radius, "max_distance": args.bf_max_dist},
            },
        )


if __name__ == "__main__":
    main()
