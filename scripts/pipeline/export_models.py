"""Unified canonical filter and 4-model exporter (DeepTTE, MetaTTE, MulT-TTE via FMM, ProbETA via Barefoot)."""
import configparser
import csv
import datetime
import gc
import glob
import json
import os
import pickle
import shutil
from collections import defaultdict
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import h5py
import numpy as np

from common import RunningStats, resample_path_with_tms

# RawTrip tuple yielded by city stream iterators:
# (row_id, driver_idx, ts_start_local, lons, lats, tms_rel, duration_s, split)
RawTrip = Tuple[int, int, int, List[float], List[float], List[float], float, str]


def load_valid_fmm_cpaths(
    matched_glob: str,
    edges_pkl: str,
    nodes_pkl: str,
    min_edges: int = 3,
    max_edges: int = 510,
) -> Tuple[Dict[int, bytes], Dict[str, int], dict, dict]:
    """Stream FMM matched CSVs and store valid cpaths compactly as int32 bytes."""
    with open(edges_pkl, "rb") as f:
        edgeinfo = pickle.load(f)
    with open(nodes_pkl, "rb") as f:
        nodeinfo = pickle.load(f)
    valid_edges = set(edgeinfo.keys())

    matched_files = sorted(glob.glob(matched_glob))
    assert matched_files, f"No FMM matched files found for: {matched_glob}"

    cpath_bytes: Dict[int, bytes] = {}
    fmm_stats = {
        "matched_rows": 0,
        "dropped_unmatched": 0,
        "dropped_cpath_len": 0,
        "dropped_missing_edge_or_node": 0,
        "valid_fmm": 0,
    }

    for mfile in matched_files:
        with open(mfile, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                fmm_stats["matched_rows"] += 1
                cpath_str = (row.get("cpath") or "").strip()
                if not cpath_str:
                    fmm_stats["dropped_unmatched"] += 1
                    continue
                cpath = [int(x) for x in cpath_str.split(",") if x]
                if not (min_edges <= len(cpath) <= max_edges):
                    fmm_stats["dropped_cpath_len"] += 1
                    continue

                ok = True
                for eid in cpath:
                    if eid not in valid_edges:
                        ok = False
                        break
                    e = edgeinfo[eid]
                    if e[2] not in nodeinfo or e[3] not in nodeinfo:
                        ok = False
                        break
                if not ok:
                    fmm_stats["dropped_missing_edge_or_node"] += 1
                    continue

                rid = int(row["id"])
                cpath_bytes[rid] = np.asarray(cpath, dtype=np.int32).tobytes()
                fmm_stats["valid_fmm"] += 1

    return cpath_bytes, fmm_stats, edgeinfo, nodeinfo


def load_valid_barefoot_roads(
    bf_matched_glob: str,
    edgeinfo: dict,
    min_roads: int = 5,
    max_roads: int = 510,
) -> Tuple[Dict[int, bytes], Dict[int, Tuple[float, float, float]], Dict[str, int]]:
    """Stream Barefoot matched CSVs and store valid roads_rle compactly as int32 bytes."""
    valid_edges = set(edgeinfo.keys())
    matched_files = sorted(glob.glob(bf_matched_glob))
    assert matched_files, f"No Barefoot matched files found for: {bf_matched_glob}"

    bf_bytes: Dict[int, bytes] = {}
    bf_meta: Dict[int, Tuple[float, float, float]] = {}  # (start_frac, end_frac, bf_dist_km)
    bf_stats = {
        "matched_rows": 0,
        "dropped_unmatched": 0,
        "dropped_roads_len": 0,
        "dropped_invalid_edge": 0,
        "valid_barefoot": 0,
    }

    for mfile in matched_files:
        with open(mfile, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                bf_stats["matched_rows"] += 1
                rle_str = (row.get("roads_rle") or "").strip()
                if not rle_str:
                    bf_stats["dropped_unmatched"] += 1
                    continue
                roads = [int(x) for x in rle_str.split(",") if x]
                if not (min_roads <= len(roads) <= max_roads):
                    bf_stats["dropped_roads_len"] += 1
                    continue

                bf_cpath_str = (row.get("bf_cpath") or "").strip()
                dist_edges = [int(x) for x in bf_cpath_str.split(",") if x] if bf_cpath_str else roads
                ok = True
                total_len_m = 0.0
                for eid in roads:
                    if eid not in valid_edges:
                        ok = False
                        break
                if ok:
                    for eid in dist_edges:
                        if eid in valid_edges:
                            total_len_m += float(edgeinfo[eid][1])
                if not ok:
                    bf_stats["dropped_invalid_edge"] += 1
                    continue

                rid = int(row["id"])
                s_frac = float(row.get("start_frac") or 1.0)
                e_frac = float(row.get("end_frac") or 1.0)
                bf_bytes[rid] = np.asarray(roads, dtype=np.int32).tobytes()
                bf_meta[rid] = (s_frac, e_frac, total_len_m / 1000.0)
                bf_stats["valid_barefoot"] += 1

    return bf_bytes, bf_meta, bf_stats


def _write_probeta_h5_part(
    out_path: str,
    slots_data: Dict[int, List[Tuple[np.ndarray, float, int, Tuple[float, float], float]]],
) -> int:
    """Write one ProbETA HDF5 file containing up to 71 time slots (1..71)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    dummy_s = np.zeros((2, 2), dtype=np.float32)
    written = 0
    with h5py.File(out_path, "w") as hf:
        for slot in range(1, 72):
            items = slots_data.get(slot)
            grp = hf.create_group(str(slot))
            grp.create_dataset("S", data=dummy_s)
            n = len(items) if items else 0
            grp.create_dataset("ntrips", data=np.int64(n))
            if n == 0:
                continue
            trip_g = grp.create_group("trip")
            time_g = grp.create_group("time")
            dev_g = grp.create_group("devid")
            rat_g = grp.create_group("ratio")
            dst_g = grp.create_group("distance")
            for idx, (roads_1idx, dur_min, rid, ratio_pair, dist_km) in enumerate(items, start=1):
                key = str(idx)
                trip_g.create_dataset(key, data=roads_1idx)
                time_g.create_dataset(key, data=np.float32(dur_min))
                dev_g.create_dataset(key, data=np.int64(rid))
                rat_g.create_dataset(key, data=np.asarray(ratio_pair, dtype=np.float32))
                dst_g.create_dataset(key, data=np.float32(dist_km))
                written += 1
    return written


def export_all_models_for_city(
    city_name: str,
    out_city_dir: str,
    fmm_matched_glob: str,
    bf_matched_glob: str,
    edges_pkl: str,
    nodes_pkl: str,
    trip_iter_fn: Callable[[Optional[set]], Iterator[RawTrip]],
    raw_stats: dict,
    extra_manifest: Optional[dict] = None,
    probeta_part_size: int = 200000,
    deeptte_chunk_size: int = 50000,
) -> dict:
    """Run two-pass canonical filtering (4-way parity) and export datasets for all 4 TTE models."""
    os.makedirs(out_city_dir, exist_ok=True)
    canon_dir = os.path.join(out_city_dir, "canonical")
    mult_dir = os.path.join(out_city_dir, "MulT-TTE")
    prob_dir = os.path.join(out_city_dir, "ProbETA")
    deep_dir = os.path.join(out_city_dir, "DeepTTE")
    meta_dir = os.path.join(out_city_dir, "MetaTTE")
    for d in (canon_dir, mult_dir, prob_dir, deep_dir, meta_dir):
        os.makedirs(d, exist_ok=True)

    print(f"[{city_name}] Loading valid FMM cpaths (MulT-TTE)...")
    fmm_bytes, fmm_stats, edgeinfo, nodeinfo = load_valid_fmm_cpaths(
        matched_glob=fmm_matched_glob,
        edges_pkl=edges_pkl,
        nodes_pkl=nodes_pkl,
        min_edges=3,
        max_edges=510,
    )
    print(f"[{city_name}] Loading valid Barefoot roads (ProbETA)...")
    bf_bytes, bf_meta, bf_stats = load_valid_barefoot_roads(
        bf_matched_glob=bf_matched_glob,
        edgeinfo=edgeinfo,
        min_roads=5,
        max_roads=510,
    )

    # Intersect FMM and Barefoot valid trip IDs immediately to free non-common bytes
    common_mm_ids = set(fmm_bytes.keys()) & set(bf_bytes.keys())
    for rid in list(fmm_bytes.keys()):
        if rid not in common_mm_ids:
            del fmm_bytes[rid]
    for rid in list(bf_bytes.keys()):
        if rid not in common_mm_ids:
            del bf_bytes[rid]
            bf_meta.pop(rid, None)
    gc.collect()
    print(
        f"[{city_name}] FMM valid={fmm_stats['valid_fmm']} | "
        f"Barefoot valid={bf_stats['valid_barefoot']} | "
        f"Both valid={len(common_mm_ids)}"
    )

    # ------------------------------------------------------------------
    # Pass 1: 4-way canonical intersection + MulT-TTE + ProbETA export
    # ------------------------------------------------------------------
    print(f"[{city_name}] Pass 1: Canonical intersection + MulT-TTE + ProbETA...")
    canonical_ids: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    canonical_set = set()
    dropped_deeptte_short = 0

    mult_rows: Dict[str, list] = {"train": [], "val": [], "test": []}
    mult_time_stats = RunningStats()
    mult_len_stats = RunningStats()
    mult_cumlen_stats = RunningStats()
    mult_ulon_stats = RunningStats()
    mult_ulat_stats = RunningStats()
    mult_vlon_stats = RunningStats()
    mult_vlat_stats = RunningStats()

    prob_buffers: Dict[str, Dict[int, list]] = {
        "train": defaultdict(list),
        "val": defaultdict(list),
        "test": defaultdict(list),
    }
    prob_buf_counts = {"train": 0, "val": 0, "test": 0}
    prob_part_idx = {"train": 0, "val": 0, "test": 0}
    prob_written_counts = {"train": 0, "val": 0, "test": 0}

    for row_id, _drv, ts_start, lons, lats, tms_rel, duration_s, split in trip_iter_fn(common_mm_ids):
        if row_id not in common_mm_ids:
            continue
        res_lngs, _, _, _ = resample_path_with_tms(lons, lats, tms_rel, step_km=0.3)
        if len(res_lngs) < 5:
            dropped_deeptte_short += 1
            del fmm_bytes[row_id]
            del bf_bytes[row_id]
            bf_meta.pop(row_id, None)
            continue

        canonical_ids[split].append(row_id)
        canonical_set.add(row_id)

        fmm_cpath = np.frombuffer(fmm_bytes[row_id], dtype=np.int32).tolist()
        bf_roads_1idx = np.frombuffer(bf_bytes[row_id], dtype=np.int32) + 1
        s_frac, e_frac, bf_dist_km = bf_meta[row_id]

        dt = datetime.datetime.fromtimestamp(ts_start, tz=datetime.timezone.utc)
        weekday = dt.weekday()
        yday = dt.timetuple().tm_yday
        minute_of_day = dt.hour * 60 + dt.minute

        mult_rows[split].append([row_id, fmm_cpath, weekday, yday, minute_of_day, float(duration_s)])
        if split == "train":
            mult_time_stats.update(float(duration_s))
            cum_len = 0.0
            for eid in fmm_cpath:
                e = edgeinfo[eid]
                elen = float(e[1])
                u_lon, u_lat = nodeinfo[e[2]][0], nodeinfo[e[2]][1]
                v_lon, v_lat = nodeinfo[e[3]][0], nodeinfo[e[3]][1]
                mult_len_stats.update(elen)
                mult_cumlen_stats.update(cum_len)
                mult_ulon_stats.update(float(u_lon))
                mult_ulat_stats.update(float(u_lat))
                mult_vlon_stats.update(float(v_lon))
                mult_vlat_stats.update(float(v_lat))
                cum_len += elen

        slot = min(71, max(1, (minute_of_day // 20) + 1))
        prob_buffers[split][slot].append(
            (bf_roads_1idx, float(duration_s) / 60.0, int(row_id), (s_frac, e_frac), bf_dist_km)
        )
        prob_buf_counts[split] += 1
        if prob_buf_counts[split] >= probeta_part_size:
            out_h5 = os.path.join(prob_dir, split, f"part_{prob_part_idx[split]:03d}.h5")
            prob_written_counts[split] += _write_probeta_h5_part(out_h5, prob_buffers[split])
            prob_part_idx[split] += 1
            prob_buffers[split].clear()
            prob_buf_counts[split] = 0

    # Flush remaining ProbETA buffers
    for split in ("train", "val", "test"):
        if prob_buf_counts[split] > 0 or prob_part_idx[split] == 0:
            out_h5 = os.path.join(prob_dir, split, f"part_{prob_part_idx[split]:03d}.h5")
            prob_written_counts[split] += _write_probeta_h5_part(out_h5, prob_buffers[split])
            prob_buffers[split].clear()
            prob_buf_counts[split] = 0

    # Save MulT-TTE .npy + network + stats.json
    mult_counts = {}
    for split in ("train", "val", "test"):
        rows = mult_rows[split]
        arr = np.empty((len(rows), 6), dtype=object)
        for i, item in enumerate(rows):
            arr[i] = item
        np.save(os.path.join(mult_dir, f"{split}.npy"), arr, allow_pickle=True)
        mult_counts[split] = len(rows)
        mult_rows[split] = []

    mult_net_dir = os.path.join(mult_dir, "network")
    os.makedirs(mult_net_dir, exist_ok=True)
    shutil.copy2(edges_pkl, os.path.join(mult_net_dir, "edges.pkl"))
    shutil.copy2(nodes_pkl, os.path.join(mult_net_dir, "nodes.pkl"))

    mult_stats = {
        "edges": len(edgeinfo),
        "nodes": len(nodeinfo),
        "counts": mult_counts,
        "time_mean": mult_time_stats.mean,
        "time_std": mult_time_stats.std,
        "scaler1_mean": [mult_len_stats.mean, mult_cumlen_stats.mean],
        "scaler1_scale": [mult_len_stats.std, mult_cumlen_stats.std],
        "scaler2_mean": [
            mult_ulon_stats.mean,
            mult_ulat_stats.mean,
            mult_vlon_stats.mean,
            mult_vlat_stats.mean,
        ],
        "scaler2_scale": [
            mult_ulon_stats.std,
            mult_ulat_stats.std,
            mult_vlon_stats.std,
            mult_vlat_stats.std,
        ],
    }
    with open(os.path.join(mult_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(mult_stats, f, indent=2)

    with open(os.path.join(prob_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_roads": len(edgeinfo),
                "counts": prob_written_counts,
                "parts": {s: prob_part_idx[s] + 1 for s in ("train", "val", "test")},
            },
            f,
            indent=2,
        )

    # Free map-matching dictionaries before Pass 2
    del fmm_bytes, bf_bytes, bf_meta, common_mm_ids, edgeinfo, nodeinfo, mult_rows, prob_buffers
    gc.collect()

    np.savez(
        os.path.join(canon_dir, "canonical_ids.npz"),
        train=np.asarray(canonical_ids["train"], dtype=np.int64),
        val=np.asarray(canonical_ids["val"], dtype=np.int64),
        test=np.asarray(canonical_ids["test"], dtype=np.int64),
    )

    canon_counts = {s: len(canonical_ids[s]) for s in ("train", "val", "test")}
    print(f"[{city_name}] Canonical counts: {canon_counts} (dropped_deeptte_short={dropped_deeptte_short})")

    # ------------------------------------------------------------------
    # Pass 2: Export DeepTTE + MetaTTE (split into 2 passes if huge)
    # ------------------------------------------------------------------
    print(f"[{city_name}] Pass 2: Exporting DeepTTE & MetaTTE...")
    deep_data_dir = os.path.join(deep_dir, "data")
    os.makedirs(deep_data_dir, exist_ok=True)

    deep_stats = {
        k: RunningStats()
        for k in ("lngs", "lats", "dist", "time", "dist_gap", "time_gap")
    }
    deep_chunk_idx = {"train": 0, "eval": 0, "test": 0}
    deep_chunk_buf = {"train": [], "eval": [], "test": []}
    deep_file_assign = {"train": [], "eval": [], "test": []}
    deep_counts = {"train": 0, "val": 0, "test": 0}

    meta_lat_stats = RunningStats()
    meta_lng_stats = RunningStats()
    meta_lbl_stats = RunningStats()
    meta_counts = {"train": 0, "val": 0, "test": 0}

    def flush_deep_chunk(dsplit: str) -> None:
        buf = deep_chunk_buf[dsplit]
        if not buf:
            return
        fname = f"{dsplit}_{deep_chunk_idx[dsplit]:03d}"
        with open(os.path.join(deep_data_dir, fname), "w", encoding="utf-8") as fout:
            for line in buf:
                fout.write(line)
        deep_file_assign[dsplit].append(fname)
        deep_chunk_idx[dsplit] += 1
        buf.clear()

    total_canon = sum(canon_counts.values())
    meta_split_groups = (
        [("train",), ("val", "test")] if total_canon > 450000 else [("train", "val", "test")]
    )

    for pass_idx, active_meta_splits in enumerate(meta_split_groups):
        meta_buf = {
            s: {"lats": [], "lngs": [], "timeID": [], "weekID": [], "labels": []}
            for s in active_meta_splits
        }
        do_deeptte = pass_idx == 0

        for row_id, driver_idx, ts_start, lons, lats, tms_rel, duration_s, split in trip_iter_fn(canonical_set):
            if row_id not in canonical_set:
                continue

            if do_deeptte:
                res_lngs, res_lats, dist_gap, time_gap = resample_path_with_tms(
                    lons, lats, tms_rel, step_km=0.3
                )
                assert len(res_lngs) >= 5
                dsplit = "eval" if split == "val" else split
                dt = datetime.datetime.fromtimestamp(ts_start, tz=datetime.timezone.utc)
                cur_time_gap = time_gap if split == "train" else [0.0] * len(res_lngs)
                record = {
                    "driverID": int(driver_idx),
                    "dateID": int(dt.day),
                    "weekID": int(dt.weekday()),
                    "timeID": int(dt.hour * 60 + dt.minute),
                    "dist": float(dist_gap[-1]),
                    "time": float(duration_s),
                    "lngs": res_lngs,
                    "lats": res_lats,
                    "states": [0] * len(res_lngs),
                    "time_gap": cur_time_gap,
                    "dist_gap": dist_gap,
                }
                deep_chunk_buf[dsplit].append(json.dumps(record) + "\n")
                deep_counts[split] += 1
                if split == "train":
                    deep_stats["lngs"].update_many(res_lngs)
                    deep_stats["lats"].update_many(res_lats)
                    deep_stats["dist"].update(record["dist"])
                    deep_stats["time"].update(record["time"])
                    if len(dist_gap) > 1:
                        deep_stats["dist_gap"].update_many(dist_gap[1:])
                    if len(time_gap) > 1:
                        deep_stats["time_gap"].update_many(time_gap[1:])
                if len(deep_chunk_buf[dsplit]) >= deeptte_chunk_size:
                    flush_deep_chunk(dsplit)

            if split in meta_buf:
                pts_time_id: List[int] = []
                pts_week_id: List[int] = []
                for t_rel in tms_rel:
                    pdt = datetime.datetime.fromtimestamp(ts_start + float(t_rel), tz=datetime.timezone.utc)
                    pts_time_id.append(int(pdt.hour))
                    pts_week_id.append(int(pdt.weekday()))
                fl_lats = [float(x) for x in lats]
                fl_lngs = [float(x) for x in lons]
                meta_buf[split]["lats"].append(fl_lats)
                meta_buf[split]["lngs"].append(fl_lngs)
                meta_buf[split]["timeID"].append(pts_time_id)
                meta_buf[split]["weekID"].append(pts_week_id)
                meta_buf[split]["labels"].append(float(duration_s))
                meta_counts[split] += 1
                if split == "train":
                    meta_lat_stats.update_many(fl_lats)
                    meta_lng_stats.update_many(fl_lngs)
                    meta_lbl_stats.update(float(duration_s))

        if do_deeptte:
            for dsplit in ("train", "eval", "test"):
                flush_deep_chunk(dsplit)

        for s in active_meta_splits:
            d = meta_buf[s]
            n = len(d["labels"])
            for key in ("lats", "lngs", "timeID", "weekID"):
                arr = np.empty(n, dtype=object)
                arr[:] = d[key]
                np.save(os.path.join(meta_dir, f"{s}.npy-{key}.npy"), arr, allow_pickle=True)
            lbl_arr = np.asarray(d["labels"], dtype=np.float32)
            np.save(os.path.join(meta_dir, f"{s}.npy-labels.npy"), lbl_arr, allow_pickle=False)
            d.clear()
        del meta_buf
        gc.collect()

    deep_cfg = {
        "data_dir": os.path.abspath(deep_data_dir),
        "train_set": deep_file_assign["train"],
        "eval_set": deep_file_assign["eval"],
        "test_set": deep_file_assign["test"],
    }
    for k, st in deep_stats.items():
        deep_cfg[f"{k}_mean"] = st.mean
        deep_cfg[f"{k}_std"] = st.std
    with open(os.path.join(deep_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(deep_cfg, f, indent=4)

    conf = configparser.ConfigParser()
    abs_meta = os.path.abspath(meta_dir)
    conf["General"] = {
        "mode": "train",
        "train_files": os.path.join(abs_meta, "train.npy"),
        "val_files": os.path.join(abs_meta, "val.npy"),
        "test_files": os.path.join(abs_meta, "test.npy"),
        "batch_size": "32",
        "gpu": "0",
        "prefix": f"{city_name.lower()}_gru64_single",
    }
    conf["Model"] = {
        "learning_rate": "1e-2",
        "lr_reduce": "0.5",
        "epoch": "7000",
        "inner_k": "10",
        "outer_step_size": "0.1",
        "model": "MSMTTEGRUAtt64Model",
        "dataset": "MyDifferDatasetWithEmbedding",
        "dataloader": "MyDataLoaderWithEmbedding",
        "use_filter_range": "false",
    }
    conf["Statistics"] = {
        "lat_means": str(meta_lat_stats.mean),
        "lng_means": str(meta_lng_stats.mean),
        "lat_stds": str(meta_lat_stats.std),
        "lng_stds": str(meta_lng_stats.std),
        "labels_means": str(meta_lbl_stats.mean),
        "labels_stds": str(meta_lbl_stats.std),
    }
    with open(os.path.join(meta_dir, "single_city_gru.conf"), "w", encoding="utf-8") as f:
        conf.write(f)

    for s in ("train", "val", "test"):
        assert (
            canon_counts[s] == mult_counts[s] == prob_written_counts[s] == deep_counts[s] == meta_counts[s]
        ), (
            f"Parity mismatch for {city_name}/{s}: canon={canon_counts[s]}, "
            f"MulT-TTE={mult_counts[s]}, ProbETA={prob_written_counts[s]}, "
            f"DeepTTE={deep_counts[s]}, MetaTTE={meta_counts[s]}"
        )

    manifest = {
        "city": city_name,
        "raw_stats": raw_stats,
        "fmm_stats": fmm_stats,
        "barefoot_stats": bf_stats,
        "dropped_deeptte_short": dropped_deeptte_short,
        "canonical_counts": canon_counts,
        "parity_verified": True,
        "extra": extra_manifest or {},
    }
    with open(os.path.join(canon_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[{city_name}] DONE! 4-model parity verified: {canon_counts}")
    return manifest
