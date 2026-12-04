#!/usr/bin/env python3
"""NepalDTM-G release: recompress every 10 km tile to the release format, write it back to R2, zip each province and
upload the zips, the model and the small files to the Zenodo draft. Never publishes.

Release format: COG, LERC + Deflate with at most 5 cm height error, no internal overviews (about half the size of
the 1 cm generation output). Each rewritten tile is checked against the original (same NaN mask, |difference| within
5 cm) before it replaces the R2 copy, and is marked with the R2 metadata g-zerr=0.05 so a re-run skips it.

Needs R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET, ZENODO_TOKEN and ZENODO_BUCKET (the draft's
file bucket URL, printed by gen/zenodo_g.py). Resumable: files already on Zenodo at the right size are skipped.
Run (from code/): python -u g/g_release.py [--workers 8] [--work /content/release]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "g")]
from g_tiles_nepal import PROVINCES, core_bounds, gdal_env, s3  # noqa: E402

ZERR = 0.05


def zenodo():
    x = requests.Session()
    x.headers["Authorization"] = f"Bearer {os.environ['ZENODO_TOKEN']}"
    return x, os.environ["ZENODO_BUCKET"].rstrip("/")


def on_zenodo(x, bucket):
    return {c["key"]: c["size"] for c in x.get(bucket).json().get("contents", [])}


def put_zenodo(x, bucket, path: Path):
    size = path.stat().st_size
    print(f"  upload {path.name} {size / 1e9:.2f} GB", flush=True)
    for attempt in range(3):
        with open(path, "rb") as f:
            r = x.put(f"{bucket}/{path.name}", data=f, timeout=None)
        if r.ok and on_zenodo(x, bucket).get(path.name) == size:
            return
        print(f"  upload attempt {attempt + 1} failed: {r.status_code} {r.text[:200]}", flush=True)
    raise SystemExit(f"upload failed: {path.name}")


def release_tile(c, r2_bucket, key: str, work: Path) -> Path:
    """The tile in release format at work/<name>, from R2; rewrites the R2 copy if it was not in release format."""
    import rasterio
    out = work / Path(key).name
    if c.head_object(Bucket=r2_bucket, Key=key).get("Metadata", {}).get("g-zerr") == str(ZERR):
        c.download_file(r2_bucket, key, str(out))
        return out
    src = work / f"src_{Path(key).name}"
    c.download_file(r2_bucket, key, str(src))
    with rasterio.open(src) as s:
        a, prof = s.read(1), s.profile
    with rasterio.open(out, "w", driver="COG", width=a.shape[1], height=a.shape[0], count=1, dtype="float32",
                       crs=prof["crs"], transform=prof["transform"], nodata=np.nan, compress="LERC_DEFLATE",
                       max_z_error=ZERR, overviews="NONE", blocksize=512) as o:
        o.write(a, 1)
    with rasterio.open(out) as s:
        b = s.read(1)
    ok = np.isfinite(a)
    if not (np.array_equal(ok, np.isfinite(b)) and np.nanmax(np.abs(b - a)) <= ZERR + 1e-4):
        raise RuntimeError(f"{key}: recompressed tile does not match the original")
    src.unlink()
    c.upload_file(str(out), r2_bucket, key, ExtraArgs={"ContentType": "image/tiff", "Metadata": {"g-zerr": str(ZERR)}})
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--work", default="/content/release")
    a = ap.parse_args()
    gdal_env()
    c, r2b = s3(), os.environ["R2_BUCKET"]
    x, zb = zenodo()
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    have = on_zenodo(x, zb)
    rows = []
    for p in PROVINCES:
        keys = sorted(o["Key"] for page in c.get_paginator("list_objects_v2").paginate(Bucket=r2b, Prefix=f"{p}/tiles/")
                      for o in page.get("Contents", []) if o["Key"].endswith(".tif"))
        rows += [(Path(k).stem, p, *core_bounds(k)) for k in keys]
        name = f"NepalDTM_G_{p}_1m.zip"
        if name in have:
            print(f"== {p}: {name} already on Zenodo", flush=True); continue
        print(f"== {p}: {len(keys)} tiles", flush=True)
        d = work / p; d.mkdir(exist_ok=True)
        with ThreadPoolExecutor(a.workers) as ex:
            files = []
            for i, f in enumerate(ex.map(lambda k: release_tile(s3(), r2b, k, d), keys), 1):
                files.append(f)
                if i % 25 == 0 or i == len(keys):
                    print(f"  {p}: {i}/{len(keys)} tiles in release format", flush=True)
        sums = d / "SHA256SUMS"
        sums.write_text("".join(f"{sha256(f)}  {f.name}\n" for f in files))
        z = work / name
        with zipfile.ZipFile(z.with_suffix(".part"), "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
            for f in files + [sums]:
                zf.write(f, f.name)
                f.unlink()
        z.with_suffix(".part").rename(z)
        put_zenodo(x, zb, z)
        z.unlink()
    small = work / "small"; small.mkdir(exist_ok=True)
    with open(small / "tiles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile", "province", "xmin", "ymin", "xmax", "ymax", "epsg"])
        w.writerows([*r, 32645] for r in sorted(rows))
    assert len(rows) == 1891, len(rows)
    for k in ("ema_150000.pt", "MODEL_CARD.md", "model.sha256"):
        c.download_file(r2b, f"model/{k}", str(small / k))
    (small / "README.txt").write_text((ROOT / "g" / "zenodo_readme_g.txt").read_text())
    have = on_zenodo(x, zb)
    for f in sorted(small.iterdir()):
        if have.get(f.name) != f.stat().st_size:
            put_zenodo(x, zb, f)
    print("done:", {k: round(v / 1e9, 2) for k, v in sorted(on_zenodo(x, zb).items())}, flush=True)


if __name__ == "__main__":
    main()
