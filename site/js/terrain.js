// Shared map setup for the home page and the viewer: the NepalDTM tiles, the colour ramp,
// the mask that hides everything outside Nepal, and point elevation read from the tiles.
// Expects the maplibregl global from its script tag.

import {LEVELS, TILE_MAX_ZOOM, TILE_SIZE, heightSource, locate, terrarium} from './dem.js';
import {stopsFor} from './palettes.js';

export {TILE_MAX_ZOOM}; // highest zoom in the archive, about 8.4 m per pixel over Nepal

export const DATA_URL = 'https://nepaldtm-data.achyutpdl.com';
// Releases of the model, newest first; ?v= picks one, no ?v= is the newest. 1.1 and 2.1 (Nov 2026) are 1.0
// and 2.0 with the Copernicus gap fill fixed (it left rings round small stereo patches); 2.x has stereo strips
// jointly adjusted to ICESat-2 photons. Each has its own tile path behind the worker and its own 8 m COGs.
// 1.0 and 2.0 are retired; ?v=1 and ?v=2 in links already shared open 1.1 and 2.1.
export const VERSIONS = {
    '2.1': {label: 'v2.1', date: 'Nov 2026', tiles: '/tiles/v2.1', cog: `${DATA_URL}/v2.1/out_v2`},
    '1.1': {label: 'v1.1', date: 'Nov 2026', tiles: '/tiles/v1.1', cog: `${DATA_URL}/v1.1/out`},
    // G: one terrain from the worker, v2.1 to zoom 14 and the generated 1 m surface at 15-17 (generated, not
    // measured). Where G has no tile, and past zoom 17 up to 20, tiles are interpolated from the coarser ones.
    g: {label: 'NepalDTM-G 1 m', date: 'Dec 2026', tiles: '/tiles/gm', cog: `${DATA_URL}/v2.1/out_v2`,
        levels: {data: 17, fill: TILE_MAX_ZOOM}, viewZoom: 20},
};
const V = new URLSearchParams(location.search).get('v');
export const VERSION = {1: '1.1', 2: '2.1', '1.0': '1.1', '2.0': '2.1'}[V] ?? (V in VERSIONS ? V : '2.1');
export const COG_URL = VERSIONS[VERSION].cog;
// Real tiles go to DATA_ZOOM; the map interpolates to VIEW_ZOOM (14 and 14 for the 8 m releases).
export const VERSION_LEVELS = VERSIONS[VERSION].levels ?? LEVELS;
export const DATA_ZOOM = VERSION_LEVELS.data;
export const VIEW_ZOOM = VERSIONS[VERSION].viewZoom ?? TILE_MAX_ZOOM;
// Tiles come from this site's own worker, which reads the archive in R2 and lets Cloudflare cache each tile
// at the edge. Reading byte ranges from the 3 GB archive missed that cache on every single tile.
export const TILE_URL = `${VERSIONS[VERSION].tiles}/{z}/{x}/{y}.webp`;
export const tileUrl = (z, x, y) => `${VERSIONS[VERSION].tiles}/${z}/${x}/${y}.webp`;
export const NEPAL_BOUNDS = [[80.06, 26.35], [88.2, 30.45]];
// The frame the map may be panned and zoomed out to: Nepal's box plus 50 km of its neighbours north and
// south, and 175 km east and west, which is what it takes for the whole country to fit beside the panel.
// Beyond it there is nothing to show. scripts/neighbours.py prints this from the margins it clips to.
export const MAX_BOUNDS = [[78.27, 25.90], [89.99, 30.93]];

// Tiles are left out where there is no terrain (the worker answers 404), and MapLibre never finishes a
// terrain tile that comes back empty, so those get a flat 0 m tile: the value the archive uses outside the
// 24 km grid. Terrarium 0 m is rgb(128, 0, 0).
let flatTile;
function flat() {
    flatTile ??= (async () => {
        const c = new OffscreenCanvas(TILE_SIZE, TILE_SIZE);
        const ctx = c.getContext('2d');
        ctx.fillStyle = 'rgb(128, 0, 0)';
        ctx.fillRect(0, 0, TILE_SIZE, TILE_SIZE);
        return (await c.convertToBlob({type: 'image/png'})).arrayBuffer();
    })();
    return flatTile;
}

// A tile past the data, or one G is missing, is interpolated (dem.js) and handed over as a lossless PNG.
async function made(z, x, y) {
    const h = await tileHeights(z, x, y);
    if (!h) return flat();
    const c = new OffscreenCanvas(TILE_SIZE, TILE_SIZE);
    c.getContext('2d').putImageData(new ImageData(terrarium(h), TILE_SIZE, TILE_SIZE), 0, 0);
    return (await c.convertToBlob({type: 'image/png'})).arrayBuffer();
}

maplibregl.addProtocol('terrain', async (params, abort) => {
    const url = params.url.replace(/^terrain:\/\//, '');
    const [z, x, y] = url.match(/(\d+)\/(\d+)\/(\d+)\.webp$/).slice(1).map(Number);
    if (z > DATA_ZOOM) return {data: await made(z, x, y)};
    const r = await fetch(url, {signal: abort.signal});
    if (r.status === 404) return {data: z > VERSION_LEVELS.fill ? await made(z, x, y) : await flat()};
    if (!r.ok) throw new Error(`tile ${r.status}`);
    return {data: await r.arrayBuffer()};
});

// The height ramp of the chosen scheme. palettes.js holds them all; imhof is the cartographic default.
export const reliefStops = (palette, theme) => stopsFor(palette, theme, 'elevation');

// Surroundings: the page around the map, the colour hiding everything outside Nepal, and the border.
// `land`/`edge` are the ground around Nepal and the lines between the countries on it: faint enough to
// read as surroundings rather than as data, so Nepal no longer looks cut out of the page.
export const THEMES = {
    light: {outside: '#e3e9f2', border: '#003893', horizon: '#f4f7fb', land: '#101d36', edge: '#101d36',
            landOpacity: 0.05, edgeOpacity: 0.16},
    dark: {outside: '#0a1528', border: '#b4bfd2', horizon: '#132442', land: '#8fa6c8', edge: '#8fa6c8',
           landOpacity: 0.07, edgeOpacity: 0.2},
    blue: {outside: '#003893', border: '#b4bfd2', horizon: '#0a429d', land: '#ffffff', edge: '#ffffff',
           landOpacity: 0.06, edgeOpacity: 0.16},
};

const sky = ({outside, horizon}) => ({'sky-color': outside, 'horizon-color': horizon, 'fog-color': outside,
    'sky-horizon-blend': 0.6, 'horizon-fog-blend': 0.6, 'fog-ground-blend': 0.7, 'atmosphere-blend': 0});

// In 3D the draped layers are cached as textures; re-applying the terrain after the next frame redraws them.
export function redrawDrape(map) {
    const terrain = map.getTerrain();
    if (terrain) {
        map.once('render', () => {
            map.setTerrain(null);
            map.setTerrain(terrain);
        });
    }
    map.triggerRepaint();
}

export function applyTheme(map, theme) {
    map.setPaintProperty('background', 'background-color', theme.outside);
    map.setPaintProperty('mask', 'fill-color', theme.outside);
    map.setPaintProperty('border', 'line-color', theme.border);
    if (map.getLayer('neighbours')) {
        map.setPaintProperty('neighbours', 'fill-color', theme.land);
        map.setPaintProperty('neighbours', 'fill-opacity', theme.landOpacity);
        map.setPaintProperty('neighbours-edge', 'line-color', theme.edge);
        map.setPaintProperty('neighbours-edge', 'line-opacity', theme.edgeOpacity);
    }
    if (map.getLayer('neighbours-label')) map.setPaintProperty('neighbours-label', 'text-color', theme.edge);
    map.setSky(sky(theme));
    redrawDrape(map);
}

export async function loadNepal() {
    const r = await fetch('/data/nepal.geojson');
    if (!r.ok) throw new Error(`boundary: HTTP ${r.status}`);
    return r.json();
}

// The surrounding land. It is decoration, so a map without it is still a map: on failure the frame is
// simply empty, as it was before.
export async function loadNeighbours() {
    try {
        const r = await fetch('/data/neighbours.geojson');
        return r.ok ? await r.json() : null;
    } catch {
        return null;
    }
}

function polygons(fc) {
    return fc.features.flatMap(f => f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates);
}

function signedArea(ring) {
    let a = 0;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) a += (ring[j][0] - ring[i][0]) * (ring[j][1] + ring[i][1]);
    return a;
}

// A large box with Nepal cut out. MapLibre reads a ring as a hole only when it winds against the outer ring.
export function outsideMask(fc) {
    const outer = [[60, 10], [110, 10], [110, 45], [60, 45], [60, 10]];
    const holes = polygons(fc).map(p => {
        const ring = p[0].slice();
        return Math.sign(signedArea(ring)) === Math.sign(signedArea(outer)) ? ring.reverse() : ring;
    });
    return {type: 'Feature', properties: {}, geometry: {type: 'Polygon', coordinates: [outer, ...holes]}};
}

export function inNepal(fc, lng, lat) {
    return polygons(fc).some(([ring]) => {
        let inside = false;
        for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
            const [xi, yi] = ring[i], [xj, yj] = ring[j];
            if ((yi > lat) !== (yj > lat) && lng < (xj - xi) * (lat - yi) / (yj - yi) + xi) inside = !inside;
        }
        return inside;
    });
}

export function terrainStyle(nepal, {exaggeration = 1.5, theme = THEMES.light, palette = 'imhof', mode = 'light',
                                     neighbours = null} = {}) {
    const {outside, border} = theme;
    const dem = {type: 'raster-dem', tiles: [`terrain://${TILE_URL}`], tileSize: TILE_SIZE, encoding: 'terrarium',
                 minzoom: 5, maxzoom: VIEW_ZOOM, bounds: [79.79, 26.08, 88.3, 30.81]};
    return {
        version: 8,
        transition: {duration: 0, delay: 0},
        sources: {
            terrain: {...dem, maxzoom: DATA_ZOOM},  // the 3D mesh needs no more than the real data
            relief: {...dem},
            nepal: {type: 'geojson', data: nepal},
            mask: {type: 'geojson', data: outsideMask(nepal)},
            ...(neighbours ? {neighbours: {type: 'geojson', data: neighbours}} : {}),
        },
        layers: [
            {id: 'background', type: 'background', paint: {'background-color': outside}},
            {id: 'land', type: 'fill', source: 'nepal', paint: {'fill-color': '#eef0f2'}},
            {id: 'relief', type: 'color-relief', source: 'relief',
             paint: {'color-relief-color': ['interpolate', ['linear'], ['elevation'], ...reliefStops(palette, mode).flat()]}},
            {id: 'hillshade', type: 'hillshade', source: 'relief',
             paint: {'hillshade-exaggeration': ['interpolate', ['linear'], ['zoom'], 5, 0.7, 9, 0.6, 12, 0.5, 15, 0.35],
                     'hillshade-shadow-color': 'rgb(64, 82, 104)', 'hillshade-highlight-color': 'rgb(255, 249, 214)',
                     'hillshade-accent-color': 'rgb(88, 102, 118)', 'hillshade-illumination-direction': 315,
                     'hillshade-illumination-anchor': 'map'}},
            {id: 'mask', type: 'fill', source: 'mask', paint: {'fill-color': outside}},
            // Drawn over the mask, which has just painted everything outside Nepal flat.
            ...(neighbours ? [
                {id: 'neighbours', type: 'fill', source: 'neighbours', filter: ['==', ['get', 'kind'], 'land'],
                 paint: {'fill-color': theme.land, 'fill-opacity': theme.landOpacity}},
                {id: 'neighbours-edge', type: 'line', source: 'neighbours', filter: ['==', ['get', 'kind'], 'edge'],
                 paint: {'line-color': theme.edge, 'line-opacity': theme.edgeOpacity, 'line-width': 1}},
            ] : []),
            {id: 'border', type: 'line', source: 'nepal',
             paint: {'line-color': border, 'line-width': ['interpolate', ['linear'], ['zoom'], 6, 1.2, 12, 2.2]}},
        ],
        terrain: {source: 'terrain', exaggeration},
        sky: sky(theme),
    };
}

// Decoded heights, shared by the hover readout, the profile tool and slope/aspect/roughness under the cursor.
export const tileHeights = heightSource(tileUrl, 400, VERSION_LEVELS);

export async function elevationAt(lng, lat, zoom = DATA_ZOOM) {
    const {z, x, y, px, py} = locate(lng, lat, zoom, DATA_ZOOM);
    const h = await tileHeights(z, x, y);
    return h ? h[py * TILE_SIZE + px] : null;
}

export const fmtM = v => `${Math.round(v).toLocaleString('en-US')} m`;
