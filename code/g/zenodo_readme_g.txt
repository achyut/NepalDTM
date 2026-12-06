NepalDTM-G: A 1 m Digital Elevation Model of Nepal from Diffusion-Based Super-Resolution Trained on Lidar (data and model)

Author: Achyut Paudel (achyut.pdl@gmail.com), Independent Researcher, ORCID 0000-0002-1459-3631. Licence: CC BY 4.0.
DOI: https://doi.org/10.5281/zenodo.24838009   Code: https://github.com/achyut/NepalDTM (branch g)

Overview

NepalDTM-G is a 1 m bare-earth digital terrain model (DTM) of all of Nepal, released in December 2026. It is generated, not measured: a conditional diffusion model trained on airborne lidar (swissALTI3D, USGS 3DEP) adds 1 m terrain detail to the measured 8 m NepalDTM v2.1 DTM (https://doi.org/10.5281/zenodo.24483836). Every 8 x 8 m block of G averages back to v2.1 (to within 1.5 mm), so G keeps the accuracy of the 8 m model and adds plausible detail inside each cell. Use it where a 1 m surface helps (hillshade, drainage, slope, visual analysis); do not read the added detail as surveyed terrain.

- Coverage: all of Nepal, 1,891 tiles of 10 x 10 km (217 GB), grouped by province.
- Tiles: download from https://nepaldtm.achyutpdl.com/data/g/ (listed in tiles.csv; too large for this record).
- Model weights: ema_150000.pt (14.0 M parameter U-Net), with a model card, in this record.
- Interactive map (choose NepalDTM-G and zoom past 15): https://nepaldtm.achyutpdl.com/map?v=g
- Code: https://github.com/achyut/NepalDTM (branch g; code/g/g_model.py, code/g/g_region.py)

What is in this record

| File | Content |
|---|---|
| ema_150000.pt | Model weights (EMA after 150,000 steps) |
| MODEL_CARD.md | Architecture, training data, sampling settings and scores |
| model.sha256 | SHA-256 of the weights |
| tiles.csv | Every tile: name, province, bounds in EPSG:32645, size in bytes, download URL |
| NepalDTM_G_1m.vrt | All of Nepal as one raster (GDAL VRT) that reads the tiles over HTTP |
| README.txt | Short guide to the files |

The tiles themselves (217 GB) are served from Cloudflare R2, not stored in this record:

- One tile: https://nepaldtm.achyutpdl.com/data/g/<province>/G_rrr_ccc.tif (the url column of tiles.csv)
- Index: https://nepaldtm.achyutpdl.com/data/g/tiles.csv
- All of Nepal: https://nepaldtm.achyutpdl.com/data/g/NepalDTM_G_1m.vrt

Provinces: koshi, madhesh, bagmati, gandaki, lumbini, karnali, sudurpashchim.

Method

1. Training: 75,521 lidar patches of 256 x 256 m (swissALTI3D and USGS 3DEP bare earth) are degraded to look like NepalDTM at 8 m (block mean plus the fitted error model of NepalDTM). A conditional U-Net learns to restore the 1 m surface from the degraded 8 m input (denoising diffusion, 150,000 steps).
2. Generation: DDIM sampling with 10 steps; the per-pixel median of 2 samples; 256 m windows every 192 m on the national 8 m grid, blended; a final projection makes every 8 x 8 m block average to the v2.1 input. The noise of each window is seeded from its grid position, so tiles join without seams.
3. Compute: NVIDIA A100 on Google Colab, about 3 minutes per full 10 km tile.

Validation

On held-out lidar the 1 m RMSE is 1.250 m against 1.294 m for bicubic interpolation of the same 8 m input (3.4% lower), and the slope maps correlate better with the lidar (0.697 against 0.627). Against ICESat-2 photons G scores about 2% worse than the 8 m model, as any added detail does under the photons' few-metre horizontal error; see the paper.

Known limitations

- The added 1 m detail is generated from patterns learned on Swiss and US lidar; it is plausible, not observed. Small features (terraces, gullies, embankments) may be invented or missed.
- Where the 8 m input is Copernicus fill rather than stereo (about 61% of Nepal), G sharpens a coarser surface; the aux layer of v2.1 shows which.
- Accuracy is that of NepalDTM v2.1 at 8 m (held-out ICESat-2 RMSE 5.12 m); G does not improve it.

Grid and format

- 1 m pixels, UTM zone 45N (EPSG:32645). Heights in metres above the EGM2008 geoid, float32, nodata NaN.
- Tiles are 9,984 x 9,984 px (9.984 km) on the NepalDTM national grid. G_rrr_ccc: row rrr and column ccc from the grid origin (easting -192,000 m, northing 3,408,000 m), so a tile's upper-left corner is easting -192000 + 9984 * ccc, northing 3408000 - 9984 * rrr.
- Format: Cloud Optimized GeoTIFF, 512 px blocks, LERC + Deflate with at most 5 cm height error (at least 25 times smaller than the model's 1.25 m error). Needs GDAL built with LERC (any recent QGIS, rasterio, or the GDAL in conda-forge).
- The server answers byte-range requests, so a tile or the VRT can be read in place without downloading it all:
  gdalinfo /vsicurl/https://nepaldtm.achyutpdl.com/data/g/NepalDTM_G_1m.vrt
  gdal_translate -projwin 250000 3066000 255000 3061000 /vsicurl/https://nepaldtm.achyutpdl.com/data/g/NepalDTM_G_1m.vrt chitwan.tif
  In QGIS: Layer > Add Raster Layer > Protocol: HTTP(S), with the VRT or a tile URL.
- Download a whole province: the url column of tiles.csv, for example
  awk -F, '$2=="bagmati"{print $9}' tiles.csv | xargs -n1 curl -O

How to cite

Paudel, A. (2026). NepalDTM-G: A 1 m Digital Elevation Model of Nepal from Diffusion-Based Super-Resolution Trained on Lidar (data and model). Zenodo. https://doi.org/10.5281/zenodo.24838009

Licence and credits

NepalDTM-G tiles and weights are CC BY 4.0; the code is MIT. Built on NepalDTM v2.1 (CC BY 4.0). Training lidar: swissALTI3D (Federal Office of Topography swisstopo, open data) and USGS 3D Elevation Program (public domain).
