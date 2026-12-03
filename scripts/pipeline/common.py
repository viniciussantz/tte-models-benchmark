"""Shared geospatial, resampling, statistics, and FMM shapefile utilities."""
import math
import os
from typing import Iterable, List, Optional, Tuple

import numpy as np
import shapefile
from pyproj import CRS, Transformer

EARTH_RADIUS_M = 6371000.0
EARTH_RADIUS_KM = 6371.0


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Great-circle distance in meters between two WGS-84 points."""
    rlon1, rlat1, rlon2, rlat2 = map(math.radians, (lon1, lat1, lon2, lat2))
    dlon = rlon2 - rlon1
    dlat = rlat2 - rlat1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2.0) ** 2
    return EARTH_RADIUS_M * 2.0 * math.asin(min(1.0, math.sqrt(a)))


def gcj02_to_wgs84(lon: float, lat: float) -> Tuple[float, float]:
    """Convert GCJ-02 (Mars coordinates) to WGS-84."""
    a = 6378245.0
    ee = 0.00669342162296594323

    def _transform_lat(x: float, y: float) -> float:
        ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
        ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
        ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320.0 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
        return ret

    def _transform_lon(x: float, y: float) -> float:
        ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
        ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        ret += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
        ret += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
        return ret

    dlat = _transform_lat(lon - 105.0, lat - 35.0)
    dlon = _transform_lon(lon - 105.0, lat - 35.0)
    radlat = lat / 180.0 * math.pi
    magic = math.sin(radlat)
    magic = 1.0 - ee * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((a * (1.0 - ee)) / (magic * sqrtmagic) * math.pi)
    dlon = (dlon * 180.0) / (a / sqrtmagic * math.cos(radlat) * math.pi)
    return lon - dlon, lat - dlat


class RunningStats:
    """Welford online accumulator for mean and population standard deviation."""

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def update_many(self, values: Iterable[float]) -> None:
        for v in values:
            self.update(float(v))

    @property
    def std(self) -> float:
        if self.count <= 0:
            return 1.0
        s = math.sqrt(self.m2 / self.count)
        return s if s > 1e-12 else 1.0


def resample_path_with_tms(
    lons: List[float],
    lats: List[float],
    tms_rel: List[float],
    step_km: float = 0.3,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """Resample a trajectory at fixed spatial intervals (step_km) using true timestamps."""
    n = len(lons)
    if n < 2:
        return [], [], [], []

    cum_dist = [0.0]
    for i in range(1, n):
        d = haversine_m(lons[i - 1], lats[i - 1], lons[i], lats[i]) / 1000.0
        cum_dist.append(cum_dist[-1] + d)

    total_dist = cum_dist[-1]
    if total_dist <= 0.0:
        return [], [], [], []

    targets = [0.0]
    d = step_km
    while d < total_dist:
        targets.append(d)
        d += step_km
    if targets[-1] < total_dist:
        targets.append(total_dist)

    new_lngs: List[float] = []
    new_lats: List[float] = []
    new_dist_gap: List[float] = []
    new_time_gap: List[float] = []
    seg_idx = 1

    for t in targets:
        while seg_idx < len(cum_dist) and cum_dist[seg_idx] < t - 1e-9:
            seg_idx += 1
        if seg_idx >= len(cum_dist):
            break

        seg_start = cum_dist[seg_idx - 1]
        seg_end = cum_dist[seg_idx]
        seg_len = seg_end - seg_start

        while seg_len < 1e-9 and seg_idx < len(cum_dist) - 1:
            seg_idx += 1
            seg_start = cum_dist[seg_idx - 1]
            seg_end = cum_dist[seg_idx]
            seg_len = seg_end - seg_start

        if seg_len < 1e-9:
            break

        ratio = (t - seg_start) / seg_len
        res_lng = lons[seg_idx - 1] + ratio * (lons[seg_idx] - lons[seg_idx - 1])
        res_lat = lats[seg_idx - 1] + ratio * (lats[seg_idx] - lats[seg_idx - 1])
        res_time = tms_rel[seg_idx - 1] + ratio * (tms_rel[seg_idx] - tms_rel[seg_idx - 1])

        new_lngs.append(float(res_lng))
        new_lats.append(float(res_lat))
        new_dist_gap.append(float(t))
        new_time_gap.append(float(res_time))

    return new_lngs, new_lats, new_dist_gap, new_time_gap


def validate_and_dedup_gps(
    lons: List[float],
    lats: List[float],
    tms: List[float],
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    min_pts: int = 4,
    min_dur_s: float = 60.0,
    max_dur_s: float = 7200.0,
    max_speed_mps: float = 50.0,
    max_step_dist_m: Optional[float] = None,
) -> Tuple[Optional[List[Tuple[float, float]]], Optional[str]]:
    """Validate raw trajectory against bbox/duration/speed bounds and deduplicate for WKT."""
    if len(lons) < min_pts:
        return None, "short"

    duration_s = float(tms[-1] - tms[0])
    if duration_s < min_dur_s or duration_s > max_dur_s:
        return None, "duration"

    dedup: List[Tuple[float, float]] = []
    prev_lon = prev_lat = prev_t = None
    for lon, lat, t in zip(lons, lats, tms):
        if not (lon_min <= lon <= lon_max and lat_min <= lat <= lat_max):
            return None, "oob"
        if prev_lon is not None:
            dt = float(t - prev_t)
            if dt < 0:
                return None, "duration"
            dist_m = haversine_m(prev_lon, prev_lat, lon, lat)
            if max_step_dist_m is not None and dist_m > max_step_dist_m:
                return None, "speed_jump"
            if dt > 0:
                if dist_m / dt > max_speed_mps:
                    return None, "speed_jump"
            elif dist_m > 100.0:
                return None, "speed_jump"
            if lon != prev_lon or lat != prev_lat:
                dedup.append((float(lon), float(lat)))
        else:
            dedup.append((float(lon), float(lat)))
        prev_lon, prev_lat, prev_t = lon, lat, t

    if len(dedup) < 2:
        return None, "stationary"
    return dedup, None


def write_fmm_shapefile(
    edges: Iterable[Tuple[int, int, int, float, str, int, List[Tuple[float, float]]]],
    out_dir: str,
    utm_epsg: int,
) -> int:
    """Write FMM-compatible projected Shapefile (.shp/.shx/.dbf/.prj).

    Each item in `edges` is `(fid, u, v, length_m, highway, oneway, coords_lonlat)`.
    """
    os.makedirs(out_dir, exist_ok=True)
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)

    out_base = os.path.join(out_dir, "edges")
    writer = shapefile.Writer(out_base, shapeType=shapefile.POLYLINE)
    writer.field("fid", "N", size=10, decimal=0)
    writer.field("u", "N", size=19, decimal=0)
    writer.field("v", "N", size=19, decimal=0)
    writer.field("length", "F", size=14, decimal=3)
    writer.field("highway", "C", size=32)
    writer.field("oneway", "N", size=2, decimal=0)

    count = 0
    for fid, u, v, length_m, highway, oneway, coords in edges:
        xs, ys = transformer.transform([p[0] for p in coords], [p[1] for p in coords])
        writer.line([list(zip(xs, ys))])
        writer.record(int(fid), int(u), int(v), float(length_m), str(highway or "")[:32], int(oneway))
        count += 1

    writer.close()
    wkt = CRS.from_epsg(utm_epsg).to_wkt("WKT1_GDAL")
    with open(out_base + ".prj", "w", encoding="utf-8") as f:
        f.write(wkt)
    return count
