import type { StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import type { GltfImageResolution } from '../gltf/gltf-images.ts';
import type { TexturedSceneGLB } from '../gltf/gltf-textured-scene.ts';
import { encodeSH9Layers } from './atlas.ts';
import { createGiLambertBaker, type LambertBakeScene, type GiBakeComponent } from './gpu-bake.ts';
import type { GpuGiTriangle } from './gpu-geometry.ts';
import { extractStaticGeometry, type GiSourceScene } from './scene-adapter.ts';
import { SurfaceIrradianceFilter } from './filter-surface-irradiance.ts';
import type { SurfaceSample, Vec2, Vec3 } from './types.ts';

export interface StaticSurfaceGiOptions {
  readonly direction: Vec3;
  readonly radiance: Vec3;
  readonly skylight?: Vec3;
  readonly component?: GiBakeComponent;
  readonly work?: { readonly raysPerSample: number; readonly samplesPerDispatch: number };
  /** Maximum world-space edge length for GI receiver refinement. */
  readonly receiverRefinement?: { readonly maxEdge: number; readonly include?: (primitive: StaticPrimitive) => boolean };
  readonly signal?: AbortSignal;
  readonly onProgress?: (detail: string) => void;
}

const spacing = .12;
const textureSize = 256;
export const surfaceGiDrawKey = (node: number, mesh: number, primitive: number) => `${node}:${mesh}:${primitive}`;

export async function bakeStaticSurfaceGi(device: GPUDevice,
  scene: Pick<TexturedSceneGLB, 'scene' | 'primitives' | 'materialDescriptors'>,
  images: GltfImageResolution | undefined, options: StaticSurfaceGiOptions,
): Promise<Map<string, Uint16Array<ArrayBuffer>>> {
  options.signal?.throwIfAborted();
  options.onProgress?.('Подготовка геометрии для GI…');
  const source = extractStaticGeometry(scene, {maxTriangles: 350_000});
  return bakeSurfaceGiSources(device, [{ source }], options, images);
}

export interface SurfaceGiSource {
  readonly source: GiSourceScene;
  /** Undefined preserves the single-scene draw keys. */
  readonly prefix?: string;
  readonly receives?: boolean;
}

/** One acceleration structure for all participating tiles. Donor-only tiles need no SH buffers. */
export async function bakeSurfaceGiSources(device: GPUDevice, sources: readonly SurfaceGiSource[],
  options: StaticSurfaceGiOptions, images?: GltfImageResolution,
): Promise<Map<string, Uint16Array<ArrayBuffer>>> {
  options.signal?.throwIfAborted();
  const { raysPerSample, samplesPerDispatch } = options.work ?? { raysPerSample: 256, samplesPerDispatch: 512 };
  if (!Number.isSafeInteger(raysPerSample) || raysPerSample < 1 || raysPerSample > 16_384 ||
      !Number.isSafeInteger(samplesPerDispatch) || samplesPerDispatch < 1 || samplesPerDispatch > 512) {
    throw new RangeError('Invalid surface GI dispatch budget');
  }
  const materials: LambertBakeScene['materials'][number][] = [];
  const materialIds = new Map<string, number>();
  const layers = new Map<number, number>();
  const triangles: GpuGiTriangle[] = [];
  const samples: SurfaceSample[] = [];
  const filter = new SurfaceIrradianceFilter();
  const runs = new Map<string, Uint32Array>();
  const empty = new Float32Array(27);
  const missing = 0xffffffff;
  for (const {source, prefix, receives = true} of sources) for (const draw of source.primitives) {
    const {source: primitive, positions, indices, material} = draw;
    const {alphaMode, alphaCutoff, doubleSided, emissiveFactor, pbrMetallicRoughness: pbr} = material.parameters;
    if (alphaMode === 'BLEND') throw new Error('Surface GI requires OPAQUE or MASK materials');
    const base = material.textures.baseColor;
    if (prefix !== undefined && base) throw new Error('Streamed surface GI currently requires untextured base color');
    if (base && (base.texCoord !== 0 || base.textureTransform)) throw new Error('Surface GI requires untransformed base color UV0');
    if (material.textures.emissive && emissiveFactor.some(v => v > 0)) throw new Error('Surface GI does not support textured emission');
    const uvs = primitive.attributes.TEXCOORD_0;
    if (base && (!uvs || uvs.normalized)) throw new Error('Surface GI requires float base color UVs');
    const colors = primitive.attributes.COLOR_0;
    if (colors && prefix === undefined && (colors.normalized || colors.values.some(v => v !== 1))) throw new Error('Surface GI does not support authored vertex tint');
    let layer: number | undefined;
    if (base) {
      layer = layers.get(base.index);
      if (layer === undefined) { layer = layers.size; layers.set(base.index, layer); }
    }
    const getMaterialId = (tint: Vec3) => {
      const key = JSON.stringify([prefix, material.sourceIndex, tint]);
      const existing = materialIds.get(key);
      if (existing !== undefined) return existing;
      const materialId = materials.length;
      materialIds.set(key, materialId);
      // Continuation uses Lambert transport. Receivers use the PBR metallic/roughness map in the material pass.
      const metal = material.textures.metallicRoughness ? 0 : pbr.metallicFactor;
      materials.push({albedo: [pbr.baseColorFactor[0] * tint[0] * (1-metal), pbr.baseColorFactor[1] * tint[1] * (1-metal),
        pbr.baseColorFactor[2] * tint[2] * (1-metal)], emission: emissiveFactor, emissionTwoSided: doubleSided,
        ...(layer === undefined ? {} : {baseColorLayer: layer})});
      return materialId;
    };
    const tintColors = prefix === undefined ? undefined : colors;
    const defaultMaterialId = tintColors ? undefined : getMaterialId([1, 1, 1]);
    const count = positions.length / 3;
    const area = new Float32Array(receives ? count : 0);
    const normals = new Float32Array(receives ? positions.length : 0);
    const centers = new Float32Array(receives ? positions.length : 0);
    const point = (v: number): Vec3 => [positions[v*3]!, positions[v*3+1]!, positions[v*3+2]!];
    const uv = (v: number): Vec2 => uvs ? [uvs.values[v*2]!, uvs.values[v*2+1]!] : [0,0];
    const refs = new Uint32Array(receives ? count : 0).fill(missing);
    if (receives) runs.set((prefix ?? '') + surfaceGiDrawKey(draw.nodeIndex, primitive.meshIndex, primitive.primitiveIndex), refs);
    const tintComponent = (vertex: number, channel: number) =>
      tintColors!.values[vertex * tintColors!.componentsPerElement + channel]!;
    if (alphaMode === 'MASK' && layer === undefined && pbr.baseColorFactor[3] < alphaCutoff) continue;
    for (let t = 0; t < indices.length; t += 3) {
      const v0=indices[t]!, v1=indices[t+1]!, v2=indices[t+2]!;
      const p0=point(v0), p1=point(v1), p2=point(v2);
      const x=p1[0]-p0[0], y=p1[1]-p0[1], z=p1[2]-p0[2];
      const a=p2[0]-p0[0], b=p2[1]-p0[1], c=p2[2]-p0[2];
      const nx=y*c-z*b, ny=z*a-x*c, nz=x*b-y*a;
      const twiceArea=Math.hypot(nx,ny,nz);
      if (twiceArea < 1e-10) continue;
      const gpuUv = [uv(v0), uv(v1), uv(v2)] as const;
      const vertices = [v0, v1, v2];
      if (tintColors?.componentsPerElement === 4 && alphaMode === 'MASK' && layer === undefined &&
          vertices.some(v => pbr.baseColorFactor[3] * tintComponent(v, 3) < alphaCutoff)) {
        throw new Error('Streamed surface GI requires opaque vertex alpha on masked triangles');
      }
      const materialId = defaultMaterialId ?? getMaterialId(([0, 1, 2] as const).map(channel =>
        vertices.reduce((sum, v) => sum + tintComponent(v, channel), 0) / 3) as unknown as Vec3);
      triangles.push({id:prefix === undefined ? draw.triangleIds[t/3]! : triangles.length, p0,p1,p2,materialId,gpuUv,
        ...(alphaMode === 'MASK' && layer !== undefined ? {gpuAlpha:{layer,uv0:gpuUv[0],uv1:gpuUv[1],uv2:gpuUv[2],
          cutoff:alphaCutoff, factor:pbr.baseColorFactor[3], vertexAlpha:[1,1,1] as Vec3}} : {})});
      if (!receives) continue;
      for (const v of vertices) {
        if (area[v]! >= twiceArea) continue;
        area[v]=twiceArea;
        normals.set([nx/twiceArea,ny/twiceArea,nz/twiceArea],v*3);
        centers.set([(p0[0]+p1[0]+p2[0])/3,(p0[1]+p1[1]+p2[1])/3,(p0[2]+p1[2]+p2[2])/3],v*3);
      }
    }
    if (!receives) continue;
    const groups = new Map<string, number>();
    for (let v=0;v<count;v++) {
      if (area[v] === 0) continue;
      const p=point(v), normal:Vec3=[normals[v*3]!,normals[v*3+1]!,normals[v*3+2]!];
      const key=`${p.map(x=>Math.floor(x/spacing)).join(',')}:${normal.map(x=>Math.round(x*6)).join(',')}`;
      let idx=groups.get(key);
      if (idx===undefined) {
        idx=samples.length; groups.set(key,idx);
        const dx=centers[v*3]!-p[0],dy=centers[v*3+1]!-p[1],dz=centers[v*3+2]!-p[2];
        const inset=Math.min(.05,.01/Math.max(1e-8,Math.hypot(dx,dy,dz)));
        samples.push({domainId:runs.size-1,uv:[0,0],position:[p[0]+dx*inset,p[1]+dy*inset,p[2]+dz*inset],geometricNormal:normal,
          supportRadius:1,coefficients:empty,gradientU:empty,gradientV:empty,sampleCount:0});
      }
      refs[v]=idx;
    }
    // Masked geometry can have disconnected islands within a triangle.
    if (alphaMode === 'OPAQUE') filter.addTriangles(indices, refs);
  }
  const rawIrradiance = new Float32Array(samples.length*27);
  let texture: GPUTexture | undefined;
  let baker: Awaited<ReturnType<typeof createGiLambertBaker>> | undefined;
  try {
    if (layers.size > device.limits.maxTextureArrayLayers) throw new Error('Surface GI exceeds device texture layer limit');
    if (layers.size) {
      texture = device.createTexture({label:'Surface GI base color', size:[textureSize,textureSize,layers.size],format:'rgba8unorm-srgb',
        usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST|GPUTextureUsage.RENDER_ATTACHMENT});
      for (const [index,layer] of layers) {
        const image=images?.textures[index]?.image;
        if (!image) throw new Error(`Missing GI base color image ${index}`);
        const bitmap=await createImageBitmap(image,{resizeWidth:textureSize,resizeHeight:textureSize,resizeQuality:'high',premultiplyAlpha:'none'});
        try {device.queue.copyExternalImageToTexture({source:bitmap},{texture,origin:[0,0,layer]},[textureSize,textureSize]);}
        finally { bitmap.close(); }
      }
    }
    const view = texture?.createView({dimension:'2d-array'});
    const binding = view && {view,sampler:device.createSampler({minFilter:'linear',magFilter:'linear',addressModeU:'repeat',addressModeV:'repeat'})};
    options.onProgress?.(`Построение BVH: ${triangles.length.toLocaleString('ru-RU')} треугольников…`);
    baker=await createGiLambertBaker(device,{triangles,materials,sunDirection:options.direction,sunIrradiance:options.radiance,
      environment:options.skylight ?? [0,0,0],environmentUpperHemisphere:true,maxBounces:5,...(binding ? {albedoTexture:{...binding,layers:layers.size},alpha:binding} : {})});
    const chunk=samplesPerDispatch;
    for (let i=0;i<samples.length;i+=chunk) {
      options.signal?.throwIfAborted();
      if (i%(chunk*4)===0) options.onProgress?.(`Расчёт рассеянного света: ${i.toLocaleString('ru-RU')} / ${samples.length.toLocaleString('ru-RU')}`);
      const rows=await baker.bakeSamples(samples.slice(i,i+chunk),0,raysPerSample,0,options.component ?? 'combined');
      rows.forEach((row,j)=>rawIrradiance.set(row.coefficients,(i+j)*27));
    }
    options.signal?.throwIfAborted();
    const irradiance = filter.apply(samples, rawIrradiance);
    const buffer = new Uint16Array(samples.length*28);
    for (let i=0;i<samples.length;i++) buffer.set(encodeSH9Layers(irradiance.subarray(i*27,i*27+27),1),i*28);
    const result=new Map<string,Uint16Array<ArrayBuffer>>();
    for (const [key,indices] of runs) {
      const packed=new Uint16Array(indices.length*28);
      indices.forEach((i,v)=>{if(i!==missing) packed.set(buffer.subarray(i*28,i*28+28),v*28);});
      result.set(key,packed);
    }
    return result;
  } finally {
    try { await baker?.dispose(); } finally {texture?.destroy();}
  }
}
