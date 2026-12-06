// Serves the terrain tiles at /tiles/<v>/{z}/{x}/{y}.webp (v1.1, v2.1, g; the old v1 and v2 paths read 1.1 and 2.1), the
// NepalDTM-G 1 m GeoTIFFs at /data/g/, and everything else from the built site.
//
// The map used to read byte ranges out of the 3 GB PMTiles archive directly. Cloudflare will not hold ranges
// of an object that size in its edge cache, so every tile travelled to R2 storage and came back in about
// 180 ms; a single view needs dozens of tiles. Served as its own small response, a tile is cacheable, and the
// second request for it is answered at the edge.
//
// The archive never changes once built, so tiles are immutable and can be cached for a year.

import { PMTiles } from "pmtiles";

// One archive per release, all in the same bucket. A corrected release gets new keys and a new tile path, so
// tiles cached as immutable under the old path are never served in its place. 1.0 and 2.0 are retired: their
// paths (/tiles/{z}/... and /tiles/v2/...) now read 1.1 and 2.1, so maps embedded with them keep working.
const V11 = "v1.1/NepalDTM_v1.1.webp.pmtiles", V21 = "v2.1/NepalDTM_v2.1.webp.pmtiles";
const ARCHIVES = { "1": V11, "v1.1": V11, "v2": V21, "v2.1": V21 };
// NepalDTM-G 1 m in bucket nepaldtm-g-1m: the national archives (four longitude bands, built across province
// borders) come first; the per-province archives fill in until they exist. A tile is served from the first archive
// whose bounds hold it and that has it; archives not built yet are skipped.
const G_ARCHIVES = [0, 1, 2, 3].map((k) => `nepal/NepalDTM_G_nepal_${k}.webp.pmtiles`).concat(
  ["bagmati", "koshi", "madhesh", "gandaki", "lumbini", "karnali", "sudurpashchim"].map(
    (p) => `${p}/NepalDTM_G_${p}.webp.pmtiles`));
const TILE_PATH = /^\/tiles\/(?:(v1\.1|v2\.1|v2|gm|g)\/)?(\d+)\/(\d+)\/(\d+)\.webp$/;
// gm: the G view's one terrain, v2.1 to zoom 14 and NepalDTM-G 1 m at 15-17 (404 where G has none; the page then
// interpolates from the zoom below).
const G_FROM = 15;
const IMMUTABLE = "public, max-age=31536000, immutable";
// NepalDTM-G downloads from the private bucket: /data/g/<province>/G_rrr_ccc.tif (10 km COG; byte ranges, so
// GDAL and QGIS can read it in place through /vsicurl/), /data/g/tiles.csv (every tile with its URL) and
// /data/g/NepalDTM_G_1m.vrt (all of Nepal as one raster).
const DATA_PATH = /^\/data\/g\/(?:(bagmati|koshi|madhesh|gandaki|lumbini|karnali|sudurpashchim)\/(G_\d{3}_\d{3}\.tif)|(tiles\.csv|NepalDTM_G_1m\.vrt))$/;

// One "bytes=a-b", "bytes=a-" or "bytes=-n" range as an R2 range; null for none or a form R2 cannot serve.
function byteRange(header) {
  const m = /^bytes=(\d*)-(\d*)$/.exec(header ?? "");
  if (!m || (m[1] === "" && m[2] === "")) return null;
  if (m[1] === "") return { suffix: Number(m[2]) };
  const offset = Number(m[1]);
  return m[2] === "" ? { offset } : { offset, length: Number(m[2]) - offset + 1 };
}

async function gData(request, env, key) {
  const head = request.method === "HEAD";
  const range = byteRange(request.headers.get("range"));
  const object = head ? await env.G1M.head(key) : await env.G1M.get(key, { range: range ?? undefined, onlyIf: request.headers });
  if (!object) return new Response("Not found", { status: 404 });
  const headers = new Headers({ "accept-ranges": "bytes", "access-control-allow-origin": "*",
    "access-control-expose-headers": "content-range, content-length, etag", "cache-control": "public, max-age=86400" });
  object.writeHttpMetadata(headers);
  headers.set("etag", object.httpEtag);
  if (head) {
    headers.set("content-length", object.size);
    return new Response(null, { headers });
  }
  if (!("body" in object)) return new Response(null, { status: 412, headers });
  if (!range) return new Response(object.body, { headers });
  const start = "suffix" in range ? Math.max(0, object.size - range.suffix) : range.offset;
  const end = range.length === undefined ? object.size - 1 : Math.min(object.size - 1, start + range.length - 1);
  headers.set("content-range", `bytes ${start}-${end}/${object.size}`);
  return new Response(object.body, { status: 206, headers });
}

// One R2 object, read in ranges. The archive's own directories are small and the PMTiles client keeps them,
// so most tile lookups cost a single range read.
class R2Source {
  constructor(bucket, key) {
    this.bucket = bucket;
    this.key = key;
  }

  getKey() {
    return this.key;
  }

  async getBytes(offset, length) {
    const object = await this.bucket.get(this.key, { range: { offset, length } });
    if (!object) throw new Error(`${this.key}: no object`);
    return { data: await object.arrayBuffer() };
  }
}

// The archives are immutable, so their directory caches are shared across requests in this isolate rather than
// rebuilt each time. They hold no request state.
const archives = {};

function open(env, version) {
  archives[version] ??= new PMTiles(new R2Source(env.TILES, ARCHIVES[version]));
  return archives[version];
}

// G archives and their headers; null once an archive is known to be missing (until the isolate restarts).
const gArchives = {};

async function gArchive(env, key) {
  if (!(key in gArchives)) {
    const a = new PMTiles(new R2Source(env.G1M, key));
    gArchives[key] = a.getHeader().then((h) => ({ a, h }), () => null);
  }
  return gArchives[key];
}

// Web-Mercator tile -> lon/lat bounds
function tileBounds(z, x, y) {
  const n = 2 ** z, lon = (v) => (v / n) * 360 - 180;
  const lat = (v) => (Math.atan(Math.sinh(Math.PI * (1 - (2 * v) / n))) * 180) / Math.PI;
  return [lon(x), lat(y + 1), lon(x + 1), lat(y)];
}

async function gTile(env, z, x, y) {
  const [w, s, e, n] = tileBounds(z, x, y);
  for (const key of G_ARCHIVES) {
    const g = await gArchive(env, key);
    if (!g || z < g.h.minZoom || z > g.h.maxZoom || e < g.h.minLon || w > g.h.maxLon || n < g.h.minLat || s > g.h.maxLat) continue;
    const t = await g.a.getZxy(z, x, y);
    if (t) return t;
  }
  return null;
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const tile = TILE_PATH.exec(url.pathname);
    const data = DATA_PATH.exec(url.pathname);
    if (!tile && !data) return env.ASSETS.fetch(request);
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method not allowed", { status: 405, headers: { allow: "GET, HEAD" } });
    }
    if (data) return gData(request, env, data[3] ?? `${data[1]}/tiles/${data[2]}`);

    const cache = caches.default;
    const hit = await cache.match(request);
    if (hit) return hit;

    const [, which, z, x, y] = tile;
    const version = which ?? "1";
    let response;
    try {
      const gm = version === "gm" && Number(z) >= G_FROM;
      const result = version === "g" || gm ? await gTile(env, Number(z), Number(x), Number(y))
        : version === "gm" ? await open(env, "v2.1").getZxy(Number(z), Number(x), Number(y))
        : await open(env, version).getZxy(Number(z), Number(x), Number(y));
      // Tiles are left out where there is no terrain. A 404 says so and, unlike a 204, the cache will hold
      // it, so the empty ground around Nepal costs one lookup rather than one per visit.
      response = result
        ? new Response(result.data, { headers: { "content-type": "image/webp", "cache-control": IMMUTABLE } })
        : new Response("", { status: 404, headers: { "cache-control": IMMUTABLE } });
    } catch (err) {
      console.error({ message: "tile read failed", tile: `${which ? which + "/" : ""}${z}/${x}/${y}`, error: String(err) });
      return new Response("Tile unavailable", { status: 502, headers: { "cache-control": "no-store" } });
    }

    ctx.waitUntil(cache.put(request, response.clone()));
    return response;
  },
};
