#!/usr/bin/env python3
"""NepalDTM-G download index: tiles.csv (every 10 km tile with its province, bounds, size and download URL) and
NepalDTM_G_1m.vrt (all of Nepal as one raster that reads the tiles in place over HTTP), both written to the root of
the R2 bucket, where the website serves them at /data/g/.

Every tile is 9,984 x 9,984 px of 1 m float32 on the national grid, so the VRT is written from the grid rather
than by opening each tile. Needs R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY and R2_BUCKET.
Run (from code/): python g/g_index.py [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "g")]
from g_tiles_nepal import CORE, PROVINCES, core_bounds, s3  # noqa: E402

BASE = "https://nepaldtm.achyutpdl.com/data/g"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="g_index")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    c, b = s3(), os.environ["R2_BUCKET"]
    rows = []
    for p in PROVINCES:
        for page in c.get_paginator("list_objects_v2").paginate(Bucket=b, Prefix=f"{p}/tiles/"):
            rows += [(o["Key"], p, o["Size"]) for o in page.get("Contents", []) if o["Key"].endswith(".tif")]
    assert len(rows) == 1891, len(rows)
    rows.sort(key=lambda r: Path(r[0]).stem)
    url = lambda k, p: f"{BASE}/{p}/{Path(k).name}"
    with open(out / "tiles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile", "province", "xmin", "ymin", "xmax", "ymax", "epsg", "bytes", "url"])
        w.writerows([Path(k).stem, p, *(int(v) for v in core_bounds(k)), 32645, n, url(k, p)] for k, p, n in rows)
    bounds = [core_bounds(k) for k, _, _ in rows]
    x0, y1 = min(v[0] for v in bounds), max(v[3] for v in bounds)
    w, h = int(max(v[2] for v in bounds) - x0), int(y1 - min(v[1] for v in bounds))
    n = int(CORE)
    src = "".join(
        f'    <ComplexSource><SourceFilename relativeToVRT="0">/vsicurl/{url(k, p)}</SourceFilename>'
        f'<SourceBand>1</SourceBand><SourceProperties RasterXSize="{n}" RasterYSize="{n}" DataType="Float32" '
        f'BlockXSize="512" BlockYSize="512"/><SrcRect xOff="0" yOff="0" xSize="{n}" ySize="{n}"/>'
        f'<DstRect xOff="{int(bx - x0)}" yOff="{int(y1 - by)}" xSize="{n}" ySize="{n}"/><NODATA>nan</NODATA></ComplexSource>\n'
        for (k, p, _), (bx, _, _, by) in zip(rows, bounds))
    vrt = out / "NepalDTM_G_1m.vrt"
    vrt.write_text(
        f'<VRTDataset rasterXSize="{w}" rasterYSize="{h}">\n  <SRS>EPSG:32645</SRS>\n'
        f'  <GeoTransform>{x0:.1f}, 1.0, 0.0, {y1:.1f}, 0.0, -1.0</GeoTransform>\n'
        f'  <VRTRasterBand dataType="Float32" band="1">\n    <NoDataValue>nan</NoDataValue>\n{src}'
        f'  </VRTRasterBand>\n</VRTDataset>\n')
    for f in ("tiles.csv", vrt.name):
        c.upload_file(str(out / f), b, f, ExtraArgs={"ContentType": "text/csv" if f.endswith(".csv") else "application/xml"})
    print(f"{len(rows)} tiles, {sum(n for *_, n in rows) / 1e9:.1f} GB; wrote and uploaded tiles.csv, {vrt.name}")


if __name__ == "__main__":
    main()
