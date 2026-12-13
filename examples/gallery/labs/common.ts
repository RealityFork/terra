import {
  createTerraBox, createTerraPlane, createTerraSphere, createTerraPbrMaterial, createTerraStaticGlbRenderer,
  Node, terraOrbitPerspectiveFrame, type TerraStaticGlbRenderer, type TerraSceneInstanceHandle,
  type TerraProgrammaticMaterial, type TerraProgrammaticMesh, type TerraStaticGlbRendererFrame,
} from '@realityfork/terra/render';
import { mat4 } from './engine-lab.ts';

export type V3 = readonly [number, number, number];
export type RendererOptions = NonNullable<Parameters<typeof createTerraStaticGlbRenderer>[1]>;
export type Frame = TerraStaticGlbRendererFrame;
export type Step = (time: number, dt: number) => void | boolean | Promise<void | boolean>;

export const colors = {
  paper: [0.74, 0.72, 0.57],
  graphite: [0.045, 0.070, 0.077],
  petrol: [0.075, 0.32, 0.33],
  glass: [0.26, 0.68, 0.58],
  rust: [0.79, 0.20, 0.084],
  gold: [0.90, 0.55, 0.16],
  ground: [0.25, 0.35, 0.34],
  slate: [0.16, 0.22, 0.24],
  pale: [0.48, 0.61, 0.57],
} as const;

export const box = createTerraBox();
export const sphere = createTerraSphere({ radius: 0.5, segments: 24, rings: 16 });
export const ground = createTerraPlane();
export const daylight = [
  { kind: 'directional', light: { directionToLight: [-0.45, 0.78, 0.56], irradiance: [2.7, 2.5, 2.15] } },
  { kind: 'directional', light: { directionToLight: [0.62, 0.48, -0.49], irradiance: [0.74, 1.02, 1.16] } },
] as const;
export const sky: V3 = [0.16, 0.23, 0.24];

export function surface(color: V3, roughness = 0.64, metal = 0, emission?: V3) {
  return createTerraPbrMaterial({
    baseColorFactor: [...color, 1], roughnessFactor: roughness, metallicFactor: metal,
    ...(emission ? { emissiveFactor: emission } : {}),
  });
}

export function transform(p: V3, s: V3 = [1, 1, 1], yaw = 0, pitch = 0, roll = 0) {
  const a = Math.cos(yaw), b = Math.sin(yaw);
  const c = Math.cos(pitch), d = Math.sin(pitch);
  const e = Math.cos(roll), f = Math.sin(roll);
  return new Float32Array([
    (a*e + b*d*f)*s[0], c*f*s[0], (-b*e + a*d*f)*s[0], 0,
    (-a*f + b*d*e)*s[1], c*e*s[1], (b*f + a*d*e)*s[1], 0,
    b*c*s[2], -d*s[2], a*c*s[2], 0, p[0], p[1], p[2], 1,
  ]);
}

export interface Part { mesh: TerraProgrammaticMesh; material: TerraProgrammaticMaterial; matrix: Float32Array; }
export function part(mesh: TerraProgrammaticMesh, material: TerraProgrammaticMaterial, p: V3, size: V3, yaw = 0, pitch = 0, roll = 0): Part {
  return { mesh, material, matrix: transform(p, size, yaw, pitch, roll) };
}
export function program(parts: readonly Part[]) {
  const meshes = [...new Set(parts.map(part => part.mesh))];
  const materials = [...new Set(parts.map(part => part.material))];
  const roots = parts.map(({ matrix }, index) => { const node = new Node('Object ' + index); node.setLocalMatrix(matrix); return node; });
  return { roots, meshes, materials, meshBindings: parts.map((item, i) => ({
    node: roots[i]!, meshIndex: meshes.indexOf(item.mesh), materialIndex: materials.indexOf(item.material),
  })), lights: [] };
}

export async function addAssets(renderer: TerraStaticGlbRenderer, groups: readonly (readonly Part[])[]) {
  return Promise.all(groups.map((parts, index) => renderer.loadSceneAsset('group-' + index, { kind: 'programmatic', scene: program(parts) })));
}

export async function renderer(canvas: HTMLCanvasElement, options: RendererOptions = {}) {
  return createTerraStaticGlbRenderer(canvas, { outputColor: 'hdr-reinhard', hdrEdgeAa: true,
    canvasSizing: 'backing-store', directLighting: 'bounded', ...options });
}

export function canvasPixels(canvas: HTMLCanvasElement, scale = 1.35) {
  const width = Math.max(1, canvas.clientWidth), height = Math.max(1, canvas.clientHeight);
  const ratio = Math.min(devicePixelRatio * scale, Math.sqrt(4_194_304 / (width * height)));
  const w = Math.max(1, Math.floor(width * ratio)), h = Math.max(1, Math.floor(height * ratio));
  return [w, h] as const;
}

export function size(canvas: HTMLCanvasElement, render: TerraStaticGlbRenderer, scale = 1.35) {
  const [w, h] = canvasPixels(canvas, scale);
  if (w === canvas.width && h === canvas.height) return undefined;
  canvas.width = w; canvas.height = h;
  return render.prepareHdrTarget();
}

export function orbit(canvas: HTMLCanvasElement, target: V3, distance: number, yaw = 0.65, pitch = 0.32,
  zoomLimits: readonly [number, number] = [0.52, 2]) {
  let current = distance;
  let pointer: { x: number; y: number; id: number } | undefined;
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 || !event.isPrimary) return;
    pointer = { x: event.clientX, y: event.clientY, id: event.pointerId };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('lostpointercapture', () => { pointer = undefined; });
  canvas.addEventListener('pointermove', event => {
    if (!pointer || pointer.id !== event.pointerId) return;
    yaw -= (event.clientX - pointer.x) * 0.006;
    pitch = Math.max(-0.14, Math.min(1.32, pitch + (event.clientY - pointer.y) * 0.006));
    pointer.x = event.clientX; pointer.y = event.clientY;
  });
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    current = Math.max(distance * zoomLimits[0],
      Math.min(distance * zoomLimits[1], current * Math.exp(Math.sign(event.deltaY) * 0.10)));
  }, { passive: false });
  canvas.addEventListener('keydown', event => {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      yaw += event.key === 'ArrowRight' ? 0.12 : -0.12;
      event.preventDefault();
    }
  });
  return (aspect = canvas.width / canvas.height, orthographic = false, fov = 0.83) => {
    const framing = current * Math.max(1, 0.97 / aspect);
    const pose = terraOrbitPerspectiveFrame(target, distance * 0.6, yaw, pitch, framing, aspect, fov);
    if (!orthographic) return pose;
    const height = Math.tan(fov / 2) * framing;
    pose.projection.set([1/(height*aspect),0,0,0, 0,1/height,0,0, 0,0,-1/(distance*12),0, 0,0,0,1]);
    mat4.multiply(pose.clip, pose.projection, pose.view);
    return pose;
  };
}

export function camera(eye: V3, to: V3, aspect: number, fov = 0.83, far = 500) {
  const view = mat4.lookAt(mat4.create(), new Float32Array(eye), new Float32Array(to), [0,1,0]);
  const projection = mat4.perspectiveZO(mat4.create(), fov, aspect, 0.15, far);
  return { view, projection, eye, clip: mat4.multiply(mat4.create(), projection, view) };
}

export function frame(pose: { clip: Float32Array; eye: V3 }, backgroundColorLinear: V3 = sky): Frame {
  return { ...sdrFrame(pose), backgroundColorLinear };
}

export function sdrFrame(pose: { clip: Float32Array; eye: V3 }): Frame {
  return { viewProjectionMatrix: pose.clip, cameraPosition: pose.eye };
}

export function ray(canvas: HTMLCanvasElement, pose: ReturnType<typeof camera>, x: number, y: number) {
  const rect = canvas.getBoundingClientRect();
  const nx = (x - rect.left) / rect.width * 2 - 1, ny = 1 - (y - rect.top) / rect.height * 2;
  const h = nx / pose.projection[0]!, v = ny / pose.projection[5]!;
  const a = pose.view;
  const direction = [a[0]! * h + a[1]! * v - a[2]!, a[4]! * h + a[5]! * v - a[6]!, a[8]! * h + a[9]! * v - a[10]!] as const;
  const unit = Math.hypot(...direction);
  return { origin: pose.eye, direction: direction.map(value => value / unit) as unknown as V3 };
}

export function project(canvas: HTMLCanvasElement, clip: Float32Array, p: V3) {
  const a = clip;
  const x = a[0]! * p[0] + a[4]! * p[1] + a[8]! * p[2] + a[12]!;
  const y = a[1]! * p[0] + a[5]! * p[1] + a[9]! * p[2] + a[13]!;
  const w = a[3]! * p[0] + a[7]! * p[1] + a[11]! * p[2] + a[15]!;
  return { x: (x / w + 1) * canvas.clientWidth * 0.5, y: (1 - y / w) * canvas.clientHeight * 0.5, w };
}

export function boxesOnFloor(scale = 1): Part[] {
  const floor = surface(colors.ground);
  const line = surface(colors.pale);
  const items = [part(box, floor, [0, -0.16, 0], [12*scale, 0.32, 12*scale])];
  for (let i = -5; i <= 5; i++) {
    items.push(part(box, line, [i*scale, 0.001, 0], [0.026, 0.003, 12*scale]));
    items.push(part(box, line, [0, 0.002, i*scale], [12*scale, 0.003, 0.026]));
  }
  return items;
}

export function updateMatrix(handle: TerraSceneInstanceHandle, worldMatrix: Float32Array) {
  return { handle, worldMatrix };
}
