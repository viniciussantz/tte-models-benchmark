"""Stream datasets/rawgps/Porto/train.csv, filter invalid trips, and emit WKT chunks + metadata."""
import argparse
import csv
import datetime
import json
import math
import os
from pyproj import Transformer

csv.field_size_limit(10**8)

# Porto network bounding box from models/MulT-TTE/utils/data_config.json
LON_MIN, LON_MAX = -8.71690, -8.56924
LAT_MIN, LAT_MAX = 41.12000, 41.22000

# Chronological split matching DeepTTE Porto methodology (2013-07-01 .. 2014-06-30)
VAL_START_TS = int(datetime.datetime(2014, 4, 1, tzinfo=datetime.timezone.utc).timestamp())
TEST_START_TS = int(datetime.datetime(2014, 5, 1, tzinfo=datetime.timezone.utc).timestamp())

MAX_STEP_DIST_M = 600.0  # 40 m/s over 15s sampling interval
MAX_TRIP_DURATION_S = 7200  # 2 hours max


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    rlon1, rlat1, rlon2, rlat2 = map(math.radians, (lon1, lat1, lon2, lat2))
    dlon = rlon2 - rlon1
    dlat = rlat2 - rlat1
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return 6371000.0 * 2.0 * math.asin(math.sqrt(a))


def process_porto(
    input_csv: str,
    out_dir: str,
    chunk_size: int = 150000,
    max_trips: int = 0,
    utm: bool = True,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    wkt_dir = os.path.join(out_dir, "wkt_chunks")
    os.makedirs(wkt_dir, exist_ok=True)

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32629", always_xy=True) if utm else None

    meta_path = os.path.join(out_dir, "trips_meta.csv")
    stats = {
        "total_rows": 0,
        "dropped_missing": 0,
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
    wkt_file = None

    def open_next_chunk():
        nonlocal chunk_idx, in_chunk, wkt_file
        if wkt_file is not None:
            wkt_file.close()
        path = os.path.join(wkt_dir, f"trips_{chunk_idx:03d}.csv")
        wkt_file = open(path, "w", encoding="utf-8", buffering=1024 * 1024)
        wkt_file.write("id;geom\n")
        chunk_idx += 1
        in_chunk = 0

    open_next_chunk()

    with open(input_csv, "r", encoding="utf-8") as fin, open(
        meta_path, "w", newline="", encoding="utf-8", buffering=1024 * 1024
    ) as fmeta:
        reader = csv.DictReader(fin)
        meta_writer = csv.writer(fmeta)
        meta_writer.writerow(["row_id", "trip_id", "taxi_id", "timestamp", "n_pts", "duration_s", "split"])

        for row_id, row in enumerate(reader):
            stats["total_rows"] += 1
            if row["MISSING_DATA"] == "True":
                stats["dropped_missing"] += 1
                continue

            poly = json.loads(row["POLYLINE"])
            n_pts = len(poly)
            if n_pts < 4:
                stats["dropped_short"] += 1
                continue

            duration_s = (n_pts - 1) * 15
            if duration_s > MAX_TRIP_DURATION_S:
                stats["dropped_duration"] += 1
                continue

            in_bbox = True
            has_jump = False
            dedup = []
            prev_lon = prev_lat = None
            for lon, lat in poly:
                if not (LON_MIN <= lon <= LON_MAX and LAT_MIN <= lat <= LAT_MAX):
                    in_bbox = False
                    break
                if prev_lon is not None:
                    if haversine_m(prev_lon, prev_lat, lon, lat) > MAX_STEP_DIST_M:
                        has_jump = True
                        break
                    if lon != prev_lon or lat != prev_lat:
                        dedup.append((lon, lat))
                else:
                    dedup.append((lon, lat))
                prev_lon, prev_lat = lon, lat

            if not in_bbox:
                stats["dropped_oob"] += 1
                continue
            if has_jump:
                stats["dropped_speed_jump"] += 1
                continue
            if len(dedup) < 2:
                stats["dropped_stationary"] += 1
                continue

            ts = int(row["TIMESTAMP"])
            if ts >= TEST_START_TS:
                split = "test"
            elif ts >= VAL_START_TS:
                split = "val"
            else:
                split = "train"

            if transformer is not None:
                xs, ys = transformer.transform([p[0] for p in dedup], [p[1] for p in dedup])
                coords_str = ",".join(f"{x:.2f} {y:.2f}" for x, y in zip(xs, ys))
            else:
                coords_str = ",".join(f"{lon:.6f} {lat:.6f}" for lon, lat in dedup)

            wkt_file.write(f"{row_id};LINESTRING({coords_str})\n")
            meta_writer.writerow([row_id, row["TRIP_ID"], row["TAXI_ID"], ts, n_pts, duration_s, split])

            stats["kept"] += 1
            stats["splits"][split] += 1
            in_chunk += 1

            if in_chunk >= chunk_size:
                open_next_chunk()

            if max_trips > 0 and stats["kept"] >= max_trips:
                break

            if stats["total_rows"] % 250000 == 0:
                print(f"Processed {stats['total_rows']} rows, kept {stats['kept']}...")

    if wkt_file is not None:
        wkt_file.close()

    # Remove trailing empty chunk if exact multiple
    last_path = os.path.join(wkt_dir, f"trips_{chunk_idx - 1:03d}.csv")
    if in_chunk == 0 and os.path.exists(last_path):
        os.remove(last_path)
        chunk_idx -= 1

    stats["num_chunks"] = chunk_idx
    with open(os.path.join(out_dir, "prepare_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("Done:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", default="datasets/rawgps/Porto/train.csv")
    parser.add_argument("--out-dir", default="datasets/ready/Porto/_fmm_work")
    parser.add_argument("--chunk-size", type=int, default=150000)
    parser.add_argument("--max-trips", type=int, default=0)
    parser.add_argument("--no-utm", action="store_true")
    args = parser.parse_args()
    process_porto(args.input_csv, args.out_dir, args.chunk_size, args.max_trips, utm=not args.no_utm)
