import { mat4 } from './engine-lab.ts';
import {
  createTerraDracoDecoder, decodeTerraDracoGlb, parseGLB, terraOrbitPerspectiveFrame, type TerraDracoModule,
} from '@realityfork/terra/render';
import dracoScript from 'draco3dgltf/draco_decoder_gltf_nodejs.js?url';
import dracoWasm from 'draco3dgltf/draco_decoder_gltf.wasm?url';
import { renderer, size, type V3 } from './common.ts';
import type { View } from './ui.ts';
import { addViewpointLink, readViewpoint, writeViewpoint, type Viewpoint } from './viewpoint.ts';
import { cityTrace } from './city-trace.ts';
import { cityRoute, drawCityBounds, routeDuration } from './city-inspection.ts';
import { createCityFlight } from './city-flight.ts';
import { cityDaylight, cityTimeLabel } from './city-light.ts';
import { planCityLod, resolveCityLod, type CityLodPlan, type CityLodTile } from './city-lod.ts';

const endpoint = new URL('https://kartta.hel.fi/3d/mesh/Helsinki_2024/2/tileset.json');
const credit = { text: 'Helsinki 3D reality mesh © City of Helsinki · CC BY 4.0', href: 'https://www.hel.fi/en/decision-making/information-on-helsinki/maps-and-geospatial-data/helsinki-3d' };
const MiB = 1024 ** 2;
const lat = 60.1688*Math.PI/180, lon = 24.9519*Math.PI/180;
const east: V3 = [-Math.sin(lon), Math.cos(lon), 0];
const up: V3 = [Math.cos(lat)*Math.cos(lon), Math.cos(lat)*Math.sin(lon), Math.sin(lat)];
const south: V3 = [Math.sin(lat)*Math.cos(lon), Math.sin(lat)*Math.sin(lon), -Math.cos(lat)];
const rad = 6378137, ecc = 0.00669437999014;

function earth(lon: number, lat: number, h: number): V3 {
  const r = rad/Math.sqrt(1-ecc * Math.sin(lat)**2);
  return [(r+h)*Math.cos(lat)*Math.cos(lon), (r+h)*Math.cos(lat)*Math.sin(lon), (r*(1-ecc)+h)*Math.sin(lat)];
}
const origin = earth(lon, lat, 12);
function dot(x: V3, y: V3) { return x[0]*y[0]+x[1]*y[1]+x[2]*y[2]; }
function local(x: V3): V3 {
  const d: V3 = [x[0]-origin[0], x[1]-origin[1], x[2]-origin[2]];
  return [dot(d,east),dot(d,up),dot(d,south)];
}
// b3dm maps glTF Y-up to the tileset's Z-up Cartesian frame before applying RTC_CENTER.
const rotation = [east[0],up[0],south[0],0, east[2],up[2],south[2],0, -east[1],-up[1],-south[1],0, 0,0,0,1];

interface Node {
  boundingVolume: { region: [number, number, number, number, number, number] };
  geometricError: number;
  content?: { uri?: string; url?: string };
  children?: Node[];
}
interface Tile extends CityLodTile {
  url?: URL;
  radius: number;
  children: Tile[];
  state: CityLodTile['state'];
  used: number;
  lastError?: string;
}
function parse(node: Node, base: URL): Tile {
  const [west, southBound, eastBound, north, lo, hi] = node.boundingVolume.region;
  const center = local(earth((west+eastBound)/2,(southBound+north)/2,(lo+hi)/2));
  const corners = [west, eastBound].flatMap(lng => [southBound,north].flatMap(phi => [lo,hi].map(h => local(earth(lng,phi,h)))));
  const radius = Math.max(...corners.map(p => Math.hypot(p[0]-center[0],p[1]-center[1],p[2]-center[2])));
  const padding = 0.5 + radius*radius/rad;
  const halfSize = ([0, 1, 2] as const).map(axis =>
    Math.max(...corners.map(p => Math.abs(p[axis]-center[axis]))) + padding) as [number, number, number];
  const name = node.content?.uri ?? node.content?.url;
  const url = name ? new URL(name, base) : undefined;
  if (url && (url.origin !== endpoint.origin || !url.pathname.startsWith('/3d/mesh/Helsinki_2024/'))) throw new Error('Unexpected Helsinki tile URL');
  const kind = url ? url.pathname.endsWith('.json') ? 'catalog' : 'mesh' : 'branch';
  return { center, radius, halfSize, error: node.geometricError, url, kind,
    children: (node.children ?? []).map(child => parse(child, base)), state: 'idle', used: 0 };
}

function encodeGlb(document: object, bin: Uint8Array) {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonBytes = Math.ceil(json.length / 4) * 4;
  const binBytes = Math.ceil(bin.length / 4) * 4;
  const bytes = new Uint8Array(28+jsonBytes+binBytes);
  const view = new DataView(bytes.buffer);
  [0x46546c67,2,bytes.length,jsonBytes,0x4e4f534a].forEach((value,i)=>view.setUint32(i*4,value,true));
  bytes.fill(0x20,20,20+jsonBytes); bytes.set(json,20);
  view.setUint32(20+jsonBytes,binBytes,true); view.setUint32(24+jsonBytes,0x004e4942,true);
  bytes.set(bin,28+jsonBytes);
  return bytes;
}

type DracoWindow = Window & { DracoDecoderModule?: (options: { wasmBinary: ArrayBuffer }) => Promise<TerraDracoModule> };
async function cityCodec(signal: AbortSignal) {
  const wasm = fetch(dracoWasm,{signal}).then(async response => {
    if (!response.ok) throw new Error('Could not load Draco WASM');
    return response.arrayBuffer();
  });
  const host = window as DracoWindow;
  if (!host.DracoDecoderModule) {
    await new Promise<void>((resolve,reject) => {
      const script=document.createElement('script');
      script.src=dracoScript;
      script.onload=()=>{script.remove();resolve();};
      script.onerror=()=>{script.remove();reject(new Error('Could not load the Draco decoder'));};
      document.head.append(script);
    });
  }
  if (!host.DracoDecoderModule) throw new Error('Draco did not register its decoder');
  return host.DracoDecoderModule({wasmBinary:await wasm});
}
async function loadCityContent(bytes: ArrayBuffer, codec: TerraDracoModule) {
  const reader = new DataView(bytes);
  if (reader.getUint32(0,true) !== 0x6d643362 || reader.getUint32(4,true) !== 1) throw new Error('Expected a b3dm tile');
  const length = reader.getUint32(12,true);
  const values = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,28,length))) as { RTC_CENTER?: V3 };
  const rtc = values.RTC_CENTER;
  if (!rtc || !rtc.every(Number.isFinite)) throw new Error('Tile is missing its RTC center');
  const payload = 28+length+reader.getUint32(16,true)+reader.getUint32(20,true)+reader.getUint32(24,true);
  const parsed = parseGLB(bytes.slice(payload));
  const doc = parsed.json as unknown as {
    extensionsUsed?: string[]; extensionsRequired?: string[]; nodes: object[];
    scenes: {nodes: number[]}[]; materials: { extensions?: object; pbrMetallicRoughness?: {baseColorTexture?: {index:number}} }[];
    accessors: { count: number; componentType: number; bufferView?: number }[];
    meshes: { primitives: { attributes: { POSITION: number }; indices?: number; extensions?: { KHR_draco_mesh_compression?: unknown } }[] }[];
  };
  // Some Helsinki exports declare UNSIGNED_SHORT even when the Draco mesh has more than 65535 vertices.
  // Promote the compressed accessor before decoding; there are no uncompressed indices to reinterpret.
  for (const { primitives } of doc.meshes) for (const primitive of primitives) {
    if (primitive.indices === undefined || !primitive.extensions?.KHR_draco_mesh_compression) continue;
    const index = doc.accessors[primitive.indices];
    const positions = doc.accessors[primitive.attributes.POSITION];
    if (index?.bufferView === undefined && index?.componentType === 5123 && positions && positions.count > 65535) {
      index.componentType = 5125;
    }
  }
  for (const material of doc.materials) {
    const texture = material.pbrMetallicRoughness?.baseColorTexture;
    // Keep the photographic appearance in shadow while letting the same texture react to the moving sun.
    Object.assign(material, { extensions: undefined, emissiveTexture: texture, emissiveFactor: [0.53, 0.53, 0.53],
      pbrMetallicRoughness: { baseColorTexture: texture, metallicFactor: 0, roughnessFactor: 1 } });
  }
  doc.extensionsUsed = doc.extensionsUsed?.filter(extension => extension === 'KHR_draco_mesh_compression');
  doc.extensionsRequired = doc.extensionsRequired?.filter(extension => extension === 'KHR_draco_mesh_compression');
  for (const scene of doc.scenes) {
    const childNodes = scene.nodes;
    scene.nodes = [doc.nodes.push({ matrix: rotation, children: childNodes }) - 1];
  }
  const glb = encodeGlb(doc, parsed.bin!);
  const decoded = parseGLB(await decodeTerraDracoGlb(glb, createTerraDracoDecoder(codec), 32*MiB));
  const mesh = decoded.json as unknown as {
    accessors: {bufferView:number; byteOffset?:number; count:number; min?:number[]; max?:number[]}[];
    bufferViews: {buffer:number; byteOffset?:number; byteStride?:number; byteLength:number}[];
    images?: {bufferView:number;mimeType:string}[];
    buffers: {byteLength:number}[];
    meshes: {primitives:{attributes:{POSITION:number}}[]}[];
  };
  const bin = decoded.bin!;
  const positions = new DataView(bin.buffer,bin.byteOffset,bin.byteLength);
  // Skyline reports rounded enclosing bounds. Terra requires bounds of the quantized positions.
  for (const item of mesh.meshes) for (const {attributes} of item.primitives) {
    const a = mesh.accessors[attributes.POSITION]!;
    const bv = mesh.bufferViews[a.bufferView]!;
    const offset = (a.byteOffset??0)+(bv.byteOffset??0);
    const step = bv.byteStride??12;
    const min=[Infinity,Infinity,Infinity], max=[-Infinity,-Infinity,-Infinity];
    for (let i=0;i<a.count;i++) for (let axis=0;axis<3;axis++) {
      const value=positions.getFloat32(offset+i*step+axis*4,true);
      min[axis]=Math.min(min[axis]!,value); max[axis]=Math.max(max[axis]!,value);
    }
    a.min=min; a.max=max;
  }
  const chunks: Uint8Array[] = [bin];
  let byteLength=bin.byteLength;
  for (const image of mesh.images??[]) {
    const source=mesh.bufferViews[image.bufferView]!;
    const start=source.byteOffset??0;
    const bitmap=await createImageBitmap(new Blob([new Uint8Array(bin.subarray(start,start+source.byteLength))],{type:image.mimeType}));
    try {
      const scale=Math.min(1,1024/Math.max(bitmap.width,bitmap.height));
      if(scale===1)continue;
      const width=Math.max(1,Math.round(bitmap.width*scale)), height=Math.max(1,Math.round(bitmap.height*scale));
      const canvas=new OffscreenCanvas(width,height);
      const context=canvas.getContext('2d')!;
      context.imageSmoothingQuality='high';
      context.drawImage(bitmap,0,0,width,height);
      const jpg=await canvas.convertToBlob({type:'image/jpeg',quality:0.90});
      const mip=new Uint8Array(await jpg.arrayBuffer());
      const padding=new Uint8Array((4-byteLength%4)%4);
      chunks.push(padding,mip);
      image.mimeType='image/jpeg';
      image.bufferView=mesh.bufferViews.push({buffer:0,byteOffset:byteLength+padding.length,byteLength:mip.length})-1;
      byteLength+=padding.length+mip.length;
    } finally { bitmap.close(); }
  }
  if(chunks.length===1)return { bytes:encodeGlb(decoded.json,bin), origin:local(rtc) };
  const bounded=new Uint8Array(byteLength);
  let offset=0;
  for (const chunk of chunks) { bounded.set(chunk,offset); offset+=chunk.length; }
  mesh.buffers[0]!.byteLength=byteLength;
  return { bytes:encodeGlb(decoded.json,bounded), origin:local(rtc) };
}

async function fetchCityTile<T>(url: URL, signal: AbortSignal, read: (response: Response) => Promise<T>): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    try {
      const response = await fetch(url, { signal });
      if (response.ok) return await read(response);
      if ((response.status !== 429 && response.status < 500) || attempt === 2) {
        throw new Error('Helsinki tile HTTP ' + response.status);
      }
      await response.body?.cancel();
    } catch (error) {
      if (signal.aborted || !(error instanceof TypeError) || attempt === 2) throw error;
    }
    await new Promise<void>(resolve => setTimeout(resolve, 350 * 2 ** attempt));
    signal.throwIfAborted();
  }
}

export async function mountCity(view: View) {
  const { canvas } = view;
  const controller = new AbortController();
  const signal = controller.signal;
  const onHide = () => controller.abort();
  window.addEventListener('pagehide', onHide, { once: true });
  view.progress('Connecting to Helsinki 3D');
  const [manifest, codec] = await Promise.all([
    fetch(endpoint,{signal}).then(async response => {
      if (!response.ok) throw new Error('The Helsinki 3D catalog is unavailable.');
      return await response.json() as {root:Node};
    }),
    cityCodec(signal),
  ]);
  const coverage = parse(manifest.root, endpoint);
  let root = coverage;
  // Enter the branch that covers the downtown camera volume.
  for (let depth=0; depth<4; depth++) {
    const focus = root.children.filter(tile=>tile.radius>1480 &&
      Math.hypot(tile.center[0],tile.center[2])<tile.radius).sort((a,b)=>
      Math.hypot(a.center[0],a.center[2])-Math.hypot(b.center[0],b.center[2]))[0];
    if (!focus) break;
    root=focus;
  }
  const render = await renderer(canvas, { worldStreaming: true, directionalShadow: { mapSize: 2048, comparisonFilter: 'linear' },
    maxDrawCount: 128, maxInputBytes: 32*MiB, maxSceneCpuBytes: 320*MiB, maxSceneGpuBytes: 384*MiB, maxSceneTextureBytes: 288*MiB });
  try {
    await render.prepareWorldDirectionalShadows();
  } catch (error) {
    await render.dispose();
    throw error;
  }
  const distance = view.range('Camera distance (m)', 440, 3000, 1380, 10);
  const bearing = view.range('Camera heading (°)', -180, 180, -35, 1);
  const day = view.range('Time of day', 0, 24, 13, 0.25);
  const params = new URLSearchParams(location.search);
  const saved = readViewpoint(params.get('pose'));
  const savedDay = Number(params.get('day'));
  if (saved && params.has('day') && Number.isFinite(savedDay)) day.value=String(savedDay);
  const timeReadout = day.labels?.[0]?.querySelector('output');
  let daylight = cityDaylight(day.valueAsNumber);
  function updateDaylight() {
    daylight = cityDaylight(day.valueAsNumber);
    const time = cityTimeLabel(day.valueAsNumber);
    day.setAttribute('aria-valuetext', time);
    if (timeReadout) timeReadout.value = time;
  }
  day.addEventListener('input', updateDaylight, { signal });
  updateDaylight();
  const report = view.output();
  let flight: { start: number; from: number; to: number } | undefined;
  let clock = 0;
  let radius = distance.valueAsNumber;
  let appliedExposure = -1;
  let shown = '';
  const maxResident = 46;
  const maxMeshJobs = 8;
  const maxCatalogJobs = 4;
  const maxLookaheadJobs = 2;
  const replacementReserve = 4;
  let inflight = 0;
  let loadingMeshes = 0;
  let loadingAhead = 0;
  let retiring = 0;
  let topology = 0;
  let planKey = '';
  let plan: CityLodPlan<Tile> | undefined;
  let publishedSplits: ReadonlySet<Tile> = new Set();
  const jobs = new Set<Promise<void>>();
  const meshDownloads = new Map<Tile, { controller: AbortController; startedAt: number }>();
  // Keep compressed source tiles available after GPU eviction so revisits do not require another download.
  const sourceCache = new Map<Tile, ArrayBuffer>();
  const sourceCacheBudget = 48 * MiB;
  let sourceCacheBytes = 0;
  const resident = new Set<Tile>();
  const failures = new Set<string>();
  const target: V3 = [-470,5,-220];
  const flightCamera = createCityFlight(canvas, signal);
  const orbitPitch = 0.69;
  const orbitYaw = () => bearing.valueAsNumber * Math.PI / 180;
  const orbitPose = () => terraOrbitPerspectiveFrame(target, 640, orbitYaw(), orbitPitch, radius,
    canvas.width/canvas.height, 0.77);
  let hasDrawnCity = false;
  let routeTime: number | undefined;
  let routePaused = false;
  let routeAtStart=false;
  let cutChanges = 0;
  const guidePose = () => {
    const station = cityRoute(routeTime ?? 0);
    return terraOrbitPerspectiveFrame(station.focus, 640, station.yaw, station.pitch, station.distance, canvas.width/canvas.height,.77);
  };

  const orbitHint = 'Select Free flight to explore with the keyboard and mouse.';
  const flightHint = 'W A S D to fly. Q / E to descend or climb. Shift to boost. Esc releases the mouse. Drag to look or double-click to lock it again.';
  const freeFlight = view.button('Free flight', button => {
    if (flightCamera.active) {
      flightCamera.stop();
    } else {
      flight = undefined;
      if (routeTime !== undefined) {
        const station = cityRoute(routeTime);
        flightCamera.start(station.eye, station.yaw, station.pitch);
        routeTime = undefined;
        pauseRoute.disabled = true;
        pauseRoute.textContent = 'Pause route';
      } else flightCamera.start(orbitPose().eye, orbitYaw(), orbitPitch);
    }
    const active = flightCamera.active;
    button.textContent = active ? 'Return to orbit' : 'Free flight';
    button.setAttribute('aria-pressed', String(active));
    distance.disabled = bearing.disabled = fly.disabled = active;
    view.hint(active ? flightHint : orbitHint, credit);
  });
  freeFlight.setAttribute('aria-pressed', 'false');
  const fly = view.button('Fly into the city', () => { flight = { start: clock, from: radius, to: radius > 1000 ? 560 : 1380 }; });
  distance.addEventListener('input', () => { radius=distance.valueAsNumber; flight=undefined; });
  const trace=cityTrace(view);
  view.button('Run Senate Square route', () => {
    trace.start();
    flightCamera.stop();
    flight = undefined;
    routeTime = 0;
    routeAtStart=true;
    routePaused = false;
    cutChanges = 0;
    freeFlight.textContent = 'Inspect from here';
    freeFlight.setAttribute('aria-pressed','false');
    distance.disabled = bearing.disabled = fly.disabled = true;
    pauseRoute.disabled = false;
    pauseRoute.textContent = 'Pause route';
    view.hint('The flight approaches Senate Square, holds beside the buildings, then pulls back. Inspect from here takes over at the current pose.',credit);
  });
  const pauseRoute = view.button('Pause route', button => {
    routePaused = !routePaused;
    button.textContent = routePaused ? 'Resume route' : 'Pause route';
  });
  pauseRoute.disabled = true;
  const bounds = document.createElement('canvas');
  bounds.hidden = true;
  bounds.style.cssText = 'position:absolute;inset:0;pointer-events:none';
  view.overlay.append(bounds);
  const debug = view.button('Show tile bounds',button => {
    bounds.hidden = !bounds.hidden;
    button.textContent = bounds.hidden ? 'Show tile bounds' : 'Hide tile bounds';
    button.setAttribute('aria-pressed',String(!bounds.hidden));
  });
  debug.setAttribute('aria-pressed','false');
  let bookmark: Viewpoint = { eye: orbitPose().eye, yaw: orbitYaw(), pitch: orbitPitch };
  if (saved) {
    flightCamera.start(saved.eye,saved.yaw,saved.pitch,false);
    bookmark=saved;
    freeFlight.textContent='Return to orbit';
    freeFlight.setAttribute('aria-pressed','true');
    distance.disabled=bearing.disabled=fly.disabled=true;
    if(params.get('bounds')==='1')debug.click();
  }
  addViewpointLink(view,url=>{
    url.searchParams.set('pose',writeViewpoint(bookmark));
    url.searchParams.set('day',day.value);
    if(bounds.hidden)url.searchParams.delete('bounds');
    else url.searchParams.set('bounds','1');
  });
  view.hint(saved ? flightHint : orbitHint, credit);

  function rememberSource(tile: Tile, source: ArrayBuffer) {
    if (sourceCache.delete(tile)) {
      sourceCache.set(tile, source);
      return;
    }
    sourceCache.set(tile, source);
    sourceCacheBytes += source.byteLength;
    for (const [oldTile, oldSource] of sourceCache) {
      if (sourceCacheBytes <= sourceCacheBudget) break;
      sourceCache.delete(oldTile);
      sourceCacheBytes -= oldSource.byteLength;
    }
  }

  function load(tile: Tile, lookahead = false) {
    if (!tile.url || tile.state !== 'idle') return;
    tile.state = 'loading';
    const url = tile.url;
    inflight++;
    const isMesh = tile.kind === 'mesh';
    const cached = sourceCache.get(tile);
    const download = isMesh && !cached ? new AbortController() : undefined;
    if (isMesh) {
      loadingMeshes++;
      if (lookahead) loadingAhead++;
    }
    if (download) meshDownloads.set(tile, { controller: download, startedAt: clock });
    const requestSignal = download ? AbortSignal.any([signal, download.signal]) : signal;
    const job = (async () => {
      if (tile.kind === 'catalog') {
        const { root } = await fetchCityTile(url, requestSignal, response => response.json() as Promise<{ root: Node }>);
        tile.children = [parse(root,url)];
        topology++;
      } else {
        const file = cached ?? await fetchCityTile(url, requestSignal, response => response.arrayBuffer());
        meshDownloads.delete(tile);
        if (file.byteLength > 12*MiB) throw new Error('Helsinki tile exceeds 12 MiB');
        const content = await loadCityContent(file, codec);
        signal.throwIfAborted();
        await render.loadWorldTile(url.href,content.bytes,{signal,origin:content.origin});
        rememberSource(tile, file);
        resident.add(tile);
      }
      tile.state = 'ready';
    })().catch(error => {
      if (download?.signal.aborted) {
        tile.state = 'idle';
        return;
      }
      tile.state='error'; tile.lastError=String(error);
      if (!signal.aborted && !failures.has(tile.lastError)) {
        failures.add(tile.lastError);
        console.warn('Helsinki tile skipped:',url.pathname,tile.lastError);
      }
    })
      .finally(() => {
        inflight--;
        if (isMesh) {
          loadingMeshes--;
          if (lookahead) loadingAhead--;
          meshDownloads.delete(tile);
        }
        jobs.delete(job);
      });
    jobs.add(job);
  }

  function retire(tile: Tile) {
    tile.state = 'retiring';
    retiring++;
    resident.delete(tile);
    const job = render.releaseWorldTile(tile.url!.href).then(() => {
      tile.state = 'idle';
    }, error => {
      tile.state = 'error';
      tile.lastError = String(error);
      if (!signal.aborted) console.warn('Helsinki tile release failed:', tile.url!.pathname, error);
    }).finally(() => {
      retiring--;
      jobs.delete(job);
    });
    jobs.add(job);
  }

  view.run(async (time, dt) => {
    clock=time;
    const resize = size(canvas, render, 1.15);
    if (resize) await resize;
    if (flight) {
      const t=Math.min(1,(clock-flight.start)/3.0);
      radius = flight.from+(flight.to-flight.from)*t*t*(3-2*t);
      distance.value = String(Math.round(radius/10)*10);
      distance.labels?.[0]?.querySelector('output')?.replaceChildren(distance.value);
      if (t === 1) flight=undefined;
    }
    fly.textContent = radius > 1000 ? 'Fly into the city' : 'Fly out';
    if (routeTime !== undefined && !routePaused && hasDrawnCity && !routeAtStart) {
      routeTime = Math.min(routeDuration,routeTime+dt);
      if (routeTime === routeDuration) { pauseRoute.disabled=true; pauseRoute.textContent='Route complete'; }
    }
    const pose = routeTime === undefined ? flightCamera.frame(dt, canvas.width/canvas.height) ?? orbitPose() : guidePose();
    const point = pose.eye;
    bookmark={eye:point,yaw:Math.atan2(pose.view[2]!,pose.view[10]!),pitch:Math.asin(Math.max(-1,Math.min(1,pose.view[6]!)))};
    const cameraKey = [...point, pose.view[2], pose.view[6], pose.view[10], canvas.width, canvas.height, topology].join('/');
    if (!plan || cameraKey !== planKey) {
      plan = planCityLod(root, { ...pose, height: canvas.height }, 36, 5, publishedSplits);
      planKey = cameraKey;
    }
    const { cut, support, groups, ahead, splits } = resolveCityLod(root, plan, publishedSplits);
    publishedSplits = splits;
    if (root.state === 'error') throw new Error(root.lastError ?? 'Unable to stream Helsinki.');
    const ids = cut.map(tile => tile.url!.href);
    const key = ids.join(' ');
    if (key !== shown) {
      render.setWorldRenderCut(ids);
      shown = key;
      cutChanges++;
    }

    // Reserve enough slots for the closest incomplete replacements to finish together.
    const active = groups.slice(0, 2);
    const keep = new Set([root, ...support, ...active.flatMap(group => group.cover)]);
    for (const tile of keep) tile.used = time;
    const pending = [...new Set(active.flatMap(group => group.pending))];
    const missingMeshes = pending.filter(tile => tile.kind === 'mesh' && tile.state === 'idle').length;
    const missingSlots = Math.max(0, resident.size + loadingMeshes + missingMeshes - maxResident);
    if (missingSlots) {
      const unused = [...resident].filter(tile => !keep.has(tile)).sort((a, b) => a.used - b.used);
      for (const tile of unused.slice(0, Math.min(missingSlots, 4 - retiring))) retire(tile);
    }
    // Open visible external catalogs independently of the mesh queue. They can reveal several finer levels.
    const visibleTiles = new Set([...plan.splits.values()].flat());
    const catalogs = new Set([...visibleTiles, ...groups.flatMap(group => group.pending)]);
    for (const tile of catalogs) {
      if (inflight - loadingMeshes >= maxCatalogJobs) break;
      if (tile.kind === 'catalog') load(tile);
    }

    const foregroundIsWaiting = active.some(group => group.priority >= 0 &&
      group.pending.some(tile => tile.kind === 'mesh' && tile.state === 'idle'));
    if (foregroundIsWaiting && loadingMeshes >= maxMeshJobs) {
      const obsolete = [...meshDownloads].filter(([tile, job]) =>
        !keep.has(tile) && !visibleTiles.has(tile) && clock - job.startedAt >= 0.65);
      for (const [, job] of obsolete.slice(0, 2)) job.controller.abort();
    }
    const canLoadMesh = () => resident.size + retiring + loadingMeshes < maxResident;
    const nextMeshes = [...new Set(ahead.flatMap(group => group.pending))]
      .filter(tile => tile.kind === 'mesh' && tile.state === 'idle' && !pending.includes(tile));
    const lookaheadSlots = Math.min(maxLookaheadJobs - loadingAhead, nextMeshes.length);
    for (const tile of pending) {
      if (loadingMeshes >= maxMeshJobs - lookaheadSlots || !canLoadMesh()) break;
      if (tile.kind === 'mesh') load(tile);
    }
    // A slow intermediate mesh need not delay downloads deeper in the visible branch.
    for (const tile of nextMeshes) {
      if (loadingAhead >= maxLookaheadJobs || loadingMeshes >= maxMeshJobs ||
          resident.size + retiring + loadingMeshes >= maxResident - replacementReserve) break;
      load(tile, true);
    }
    for (const tile of pending) {
      if (loadingMeshes >= maxMeshJobs || !canLoadMesh()) break;
      if (tile.kind === 'mesh') load(tile);
    }
    const { sky, exposure, sun } = daylight;
    if (exposure !== appliedExposure) {
      await render.setHdrExposure(exposure);
      appliedExposure = exposure;
    }
    if (!bounds.hidden) drawCityBounds(bounds, canvas, pose.clip, cut);
    pose.view[12]=pose.view[13]=pose.view[14]=0;
    mat4.multiply(pose.clip,pose.projection,pose.view);
    render.render({viewProjectionMatrix:pose.clip,cameraPosition:[0,0,0],worldOrigin:point,
      backgroundColorLinear: sky,
    }, { worldDirectionalShadow: sun });
    canvas.dataset.tiles=String(cut.length);
    const height = flightCamera.active ? ' · Height ' + Math.round(point[1]) + ' m' : '';
    report.value=cut.length + (cut.length===1?' tile':' tiles') + ' visible · ' + resident.size + ' resident' + height;
    if (routeTime !== undefined) {
      trace.sample(routeTime,point,cut,resident.size,loadingMeshes,cutChanges,routePaused);
      if(cut.length)routeAtStart=false;
      report.value += ' · Route ' + routeTime.toFixed(1) + ' / 30 s';
    }
    if (!bounds.hidden && cut.length) {
      const errors = cut.map(tile => tile.error);
      report.value += ' · Visible geometric error ' + Math.min(...errors).toFixed(2) + '–' + Math.max(...errors).toFixed(2) + ' m · ' + cutChanges + ' cut changes';
    }
    if (cut.length) hasDrawnCity = true;
    const waiting = !hasDrawnCity && plan.priority.has(root);
    if (waiting) view.progress('Streaming the first city tiles');
    return !waiting;
  }, () => {
    trace.dispose();onHide();
    if (render.status === 'ready') render.setWorldRenderCut([]);
    void Promise.allSettled(jobs).then(() => {
      sourceCache.clear();
      return render.dispose();
    });
  });
}
