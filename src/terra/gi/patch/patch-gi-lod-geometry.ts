import { determinant3x3, inverseTranspose3x3 } from '../../geometry/normal-transform.ts';
import type { TerraPatchGiSurfaceSample } from './patch-diffuse-gi-interpolation.ts';

/** Reduced geometry only: source GI samples and streams remain owned by the existing GI raster. */
export interface TerraPatchGiLodReducedItem {
  readonly sourceDrawIndex: number;
  readonly levelIndex: number;
  readonly worldMatrix: Float32Array;
  /** Validated LOD position/normal/UV/tangent/color stream, 16 f32 per vertex. */
  readonly vertices: Float32Array;
  readonly indices: Uint32Array;
}
export interface TerraPatchGiLodReducedDraw {
  readonly sourceDrawIndex: number;
  readonly levelIndex: number;
  readonly firstSampleIndex: number;
  readonly triangleCount: number;
  readonly vertices: Float32Array;
  readonly indices: Uint32Array;
  readonly patchIndices: Uint32Array;
}
export interface TerraPatchGiLodReducedGeometry {
  readonly draws: readonly TerraPatchGiLodReducedDraw[];
  /** Only reduced samples; append after the unchanged source samples. */
  readonly surfaceSamples: readonly TerraPatchGiSurfaceSample[];
  readonly totalSampleCount: number;
  readonly gpuBytes: number;
  /** Bounded logical output payload, not an estimate of physical JavaScript heap. */
  readonly logicalBytes: number;
}
export class TerraPatchGiLodGeometryError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraPatchGiLodGeometryError'; }
}
const MAX_SAMPLES = 128;
const MAX_REDUCED_DRAWS = 128;
const MAX_VERTICES_PER_LEVEL = 16384;
const MAX_LOGICAL_BYTES = 128 * (216 + 256 + 128);
function fail(message: string): never { throw new TerraPatchGiLodGeometryError(message); }
function fixedArray(value: Float32Array | Uint32Array): boolean {
  return value.buffer instanceof ArrayBuffer &&
    (value.buffer as ArrayBuffer & { readonly resizable?: boolean }).resizable !== true;
}
function id(value: number, label: string, min: number): void {
  if (!Number.isSafeInteger(value) || value < min) fail(label + ' is invalid');
}
function point(matrix: Float32Array, vertex: Float32Array, offset: number): [number,number,number] {
  const x=vertex[offset]!, y=vertex[offset+1]!, z=vertex[offset+2]!;
  const p:[number,number,number] = [
    Math.fround(matrix[0]!*x+matrix[4]!*y+matrix[8]!*z+matrix[12]!),
    Math.fround(matrix[1]!*x+matrix[5]!*y+matrix[9]!*z+matrix[13]!),
    Math.fround(matrix[2]!*x+matrix[6]!*y+matrix[10]!*z+matrix[14]!),
  ];
  if (p.some(v => !Number.isFinite(v) || Math.abs(v)>1e4)) fail('world position is outside GI range');
  return p;
}

/**
 * Builds detached reduced-level raster streams and world-space interpolation samples.
 * Caller owns input provenance/mapping and resource lifetime; this function neither
 * chooses LOD levels nor allocates GPU resources. Failures return no partial output.
 */
export function prepareTerraPatchGiLodReducedGeometry(
  sourceSampleCount: number,
  items: readonly TerraPatchGiLodReducedItem[],
  options: { readonly maxBytes?: number } = {},
): TerraPatchGiLodReducedGeometry {
  id(sourceSampleCount,'sourceSampleCount',1);
  if (sourceSampleCount > MAX_SAMPLES || !Array.isArray(items) || items.length > MAX_REDUCED_DRAWS) fail('GI sample or draw cap exceeded');
  const maxBytes = options.maxBytes ?? MAX_LOGICAL_BYTES;
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 0 || maxBytes > MAX_LOGICAL_BYTES) fail('maxBytes is invalid');
  let triangles=0;
  const seen=new Set<string>();
  for (let i=0;i<items.length;i++) {
    if (!Object.hasOwn(items,i)) fail('reduced items must be dense');
    const item: TerraPatchGiLodReducedItem=items[i]!;
    if (!item || typeof item !== 'object') fail('reduced item is invalid');
    id(item.sourceDrawIndex,'sourceDrawIndex',0); id(item.levelIndex,'levelIndex',1);
    const key=item.sourceDrawIndex+':'+item.levelIndex;
    if (seen.has(key)) fail('duplicate reduced draw'); seen.add(key);
    if (!(item.worldMatrix instanceof Float32Array) || item.worldMatrix.length!==16 || !fixedArray(item.worldMatrix) ||
        !(item.vertices instanceof Float32Array) || item.vertices.length===0 || item.vertices.length%16!==0 ||
        item.vertices.length/16>MAX_VERTICES_PER_LEVEL || !fixedArray(item.vertices) ||
        !(item.indices instanceof Uint32Array) || item.indices.length===0 || item.indices.length%3!==0 || !fixedArray(item.indices)) fail('reduced geometry is invalid');
    triangles+=item.indices.length/3;
    if (!Number.isSafeInteger(triangles) || sourceSampleCount+triangles>MAX_SAMPLES) fail('GI sample cap exceeded');
  }
  const gpuBytes=triangles*216, logicalBytes=gpuBytes+triangles*256+items.length*128;
  if (!Number.isSafeInteger(logicalBytes) || logicalBytes>maxBytes) fail('GI reduced geometry budget exceeded');
  const draws:TerraPatchGiLodReducedDraw[]=[], samples:TerraPatchGiSurfaceSample[]=[];
  for (const item of items as readonly TerraPatchGiLodReducedItem[]) {
    const matrix=item.worldMatrix;
    if (matrix.some(v=>!Number.isFinite(v)) || matrix[3]!==0 || matrix[7]!==0 || matrix[11]!==0 || matrix[15]!==1) fail('world matrix must be finite affine');
    try { inverseTranspose3x3(matrix); } catch { fail('world matrix must have an invertible normal transform'); }
    const mirrored=determinant3x3(matrix)<0, vertexCount=item.vertices.length/16;
    const expanded=new Float32Array(item.indices.length*16), indices=new Uint32Array(item.indices.length), patchIndices=new Uint32Array(item.indices.length);
    const firstSampleIndex=sourceSampleCount+samples.length;
    for (let triangle=0;triangle<item.indices.length/3;triangle++) {
      const points:[number,number,number][]=[];
      for (let corner=0;corner<3;corner++) {
        const output=triangle*3+corner, input=item.indices[output]!;
        if (input>=vertexCount) fail('reduced index is outside vertex stream');
        const offset=input*16;
        for(let c=0;c<16;c++) {
          const v=item.vertices[offset+c]!;
          if (!Number.isFinite(v)) fail('reduced vertex contains a non-finite value');
          expanded[output*16+c]=v;
        }
        points.push(point(matrix,item.vertices,offset));
        indices[output]=output; patchIndices[output]=firstSampleIndex+triangle;
      }
      const [a,b,c]=points as [[number,number,number],[number,number,number],[number,number,number]];
      const u=[b[0]-a[0],b[1]-a[1],b[2]-a[2]],v=[c[0]-a[0],c[1]-a[1],c[2]-a[2]];
      const cross=[u[1]!*v[2]!-u[2]!*v[1]!,u[2]!*v[0]!-u[0]!*v[2]!,u[0]!*v[1]!-u[1]!*v[0]!];
      const length=Math.hypot(...cross), area=Math.fround(length*.5);
      if (!Number.isFinite(length) || length<=1e-10 || !Number.isFinite(area) || area<=0 || area>1e4) fail('reduced world triangle is degenerate or outside GI area range');
      const normal=cross.map(x=>Math.fround((mirrored?-x:x)/length)) as [number,number,number];
      const position=normal.map((n,i)=>Math.fround(Math.fround((a[i]!+b[i]!+c[i]!)/3)+n*.05)) as [number,number,number];
      if (position.some(v=>!Number.isFinite(v)||Math.abs(v)>1e4)) fail('reduced surface sample is outside GI range');
      samples.push(Object.freeze({position:Object.freeze(position),normal:Object.freeze(normal)}));
    }
    draws.push(Object.freeze({sourceDrawIndex:item.sourceDrawIndex,levelIndex:item.levelIndex,firstSampleIndex,
      triangleCount:item.indices.length/3,vertices:expanded,indices,patchIndices}));
  }
  return Object.freeze({draws:Object.freeze(draws),surfaceSamples:Object.freeze(samples),
    totalSampleCount:sourceSampleCount+samples.length,gpuBytes,logicalBytes});
}
