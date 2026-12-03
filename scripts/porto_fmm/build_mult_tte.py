"""Convert FMM matched Porto output + trips_meta.csv into MulT-TTE .npy dataset."""
import argparse
import csv
import datetime
import glob
import json
import os
import pickle
import shutil
import numpy as np


def build_mult_tte(
    meta_csv: str,
    matched_glob: str,
    edges_pkl: str,
    nodes_pkl: str,
    net_dir: str,
    out_dir: str,
    min_edges: int = 3,
    max_edges: int = 510,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    with open(edges_pkl, "rb") as f:
        edgeinfo = pickle.load(f)
    with open(nodes_pkl, "rb") as f:
        nodeinfo = pickle.load(f)
    valid_edges = set(edgeinfo.keys())

    # Load trip metadata indexed by row_id
    meta = {}
    with open(meta_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rid = int(row["row_id"])
            meta[rid] = (int(row["timestamp"]), int(row["duration_s"]), row["split"])

    splits = {"train": [], "val": [], "test": []}
    stats = {
        "matched_rows": 0,
        "dropped_unmatched": 0,
        "dropped_len": 0,
        "dropped_missing_edge_or_node": 0,
        "kept": {"train": 0, "val": 0, "test": 0},
    }

    matched_files = sorted(glob.glob(matched_glob))
    assert matched_files, f"No matched files found for pattern: {matched_glob}"

    for mfile in matched_files:
        print(f"Reading {mfile}...")
        with open(mfile, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                stats["matched_rows"] += 1
                cpath_str = (row.get("cpath") or "").strip()
                if not cpath_str:
                    stats["dropped_unmatched"] += 1
                    continue

                cpath = [int(x) for x in cpath_str.split(",") if x]
                if not (min_edges <= len(cpath) <= max_edges):
                    stats["dropped_len"] += 1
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
                    stats["dropped_missing_edge_or_node"] += 1
                    continue

                rid = int(row["id"])
                ts, dur, split = meta[rid]
                dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
                weekday = dt.weekday()
                yday = dt.timetuple().tm_yday
                minute_of_day = dt.hour * 60 + dt.minute

                splits[split].append([rid, cpath, weekday, yday, minute_of_day, dur])
                stats["kept"][split] += 1

    for split in ("train", "val", "test"):
        arr = np.empty((len(splits[split]), 6), dtype=object)
        for i, item in enumerate(splits[split]):
            arr[i] = item
        out_path = os.path.join(out_dir, f"{split}.npy")
        np.save(out_path, arr, allow_pickle=True)
        print(f"Saved {out_path} shape={arr.shape}")

    # Compute exact train normalization stats for reference / data_config.json
    train_times = np.array([x[5] for x in splits["train"]], dtype=np.float64)
    stats["train_time_mean"] = float(train_times.mean()) if len(train_times) else 0.0
    stats["train_time_std"] = float(train_times.std()) if len(train_times) else 1.0

    # Copy network-porto so datasets/ready/Porto/MulT-TTE is self-contained
    dst_net = os.path.join(out_dir, "network-porto")
    if not os.path.exists(dst_net):
        shutil.copytree(net_dir, dst_net)

    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("Stats:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-csv", default="datasets/ready/Porto/_fmm_work/trips_meta.csv")
    parser.add_argument("--matched-glob", default="datasets/ready/Porto/_fmm_work/matched/matched_*.csv")
    parser.add_argument("--edges-pkl", default="models/MulT-TTE/data/porto/network-porto/porto_edges_new_simplify.pkl")
    parser.add_argument("--nodes-pkl", default="models/MulT-TTE/data/porto/network-porto/porto_nodes_new.pkl")
    parser.add_argument("--net-dir", default="models/MulT-TTE/data/porto/network-porto")
    parser.add_argument("--out-dir", default="datasets/ready/Porto/MulT-TTE")
    args = parser.parse_args()
    build_mult_tte(
        args.meta_csv,
        args.matched_glob,
        args.edges_pkl,
        args.nodes_pkl,
        args.net_dir,
        args.out_dir,
    )
