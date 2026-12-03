"""Build a complete FMM-compatible Shapefile (including .dbf) from MulT-TTE's network-porto."""
import argparse
import csv
import os
import shutil
import shapefile
from pyproj import Transformer

EPSG_32629_PRJ = (
    'PROJCS["WGS 84 / UTM zone 29N",GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],'
    'UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-9],'
    'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],'
    'PARAMETER["false_northing",0],UNIT["metre",1]]'
)


def build_shapefile(net_dir: str, out_dir: str, utm: bool = True) -> None:
    os.makedirs(out_dir, exist_ok=True)
    shp_path = os.path.join(net_dir, "edges.shp")
    shx_path = os.path.join(net_dir, "edges.shx")
    csv_path = os.path.join(net_dir, "edges.csv")
    prj_path = os.path.join(net_dir, "edges.prj")

    reader = shapefile.Reader(shp=shp_path, shx=shx_path)
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(reader) == len(rows), f"Shape/CSV mismatch: {len(reader)} vs {len(rows)}"

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32629", always_xy=True) if utm else None

    out_base = os.path.join(out_dir, "edges")
    writer = shapefile.Writer(out_base, shapeType=shapefile.POLYLINE)
    writer.field("fid", "N", size=10, decimal=0)
    writer.field("u", "N", size=19, decimal=0)
    writer.field("v", "N", size=19, decimal=0)
    writer.field("length", "F", size=14, decimal=3)
    writer.field("highway", "C", size=32)
    writer.field("oneway", "N", size=2, decimal=0)

    for idx, (shape, row) in enumerate(zip(reader.shapes(), rows)):
        fid = int(row["fid"])
        assert fid == idx, f"Expected fid=={idx}, got {fid}"
        u = int(row["u"])
        v = int(row["v"])
        length = float(row["length"]) if row["length"] else 0.0
        highway = (row["highway"] or "")[:32]
        oneway = int(row["oneway"]) if row["oneway"] else 0

        pts = shape.points
        if transformer is not None:
            xs, ys = transformer.transform([p[0] for p in pts], [p[1] for p in pts])
            pts = list(zip(xs, ys))

        writer.line([pts])
        writer.record(fid, u, v, length, highway, oneway)

    writer.close()
    if utm:
        with open(out_base + ".prj", "w", encoding="utf-8") as f:
            f.write(EPSG_32629_PRJ)
    elif os.path.exists(prj_path):
        shutil.copy2(prj_path, out_base + ".prj")
    print(f"Wrote {len(rows)} edges (utm={utm}) to {out_base}.shp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--net-dir", default="models/MulT-TTE/data/porto/network-porto")
    parser.add_argument("--out-dir", default="datasets/ready/Porto/_fmm_work/network")
    parser.add_argument("--no-utm", action="store_true")
    args = parser.parse_args()
    build_shapefile(args.net_dir, args.out_dir, utm=not args.no_utm)
