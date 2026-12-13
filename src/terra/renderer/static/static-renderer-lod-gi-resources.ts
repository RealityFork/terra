import type { TerraPatchGiLodReducedGeometry } from '../../gi/patch/patch-gi-lod-geometry.ts';
import type { TerraStaticCompactLodGiMapping } from './static-renderer-lod-gi-mapping.ts';

/** Scene-owned expanded reduced GI streams. Source GI streams remain borrowed. */
export interface TerraStaticLodGiDrawBuffers {
  readonly sourceDrawIndex: number;
  readonly levelIndex: number;
  readonly vertex: GPUBuffer;
  readonly index: GPUBuffer;
  readonly patchIds: GPUBuffer;
  readonly indexCount: number;
}
export interface TerraStaticLodGiResources {
  readonly draws: readonly TerraStaticLodGiDrawBuffers[];
  readonly gpuBytes: number;
  /** The caller-supplied retirement fence completes, or device loss is observed, before destruction. */
  dispose(): Promise<void>;
}

/**
 * Upload validated, bounded per-instance reduced GI streams. The fence callback
 * must not resolve until queued work is complete or device loss is observed.
 */
export async function createTerraStaticLodGiResources(
  device: GPUDevice, geometry: TerraPatchGiLodReducedGeometry,
  options: { readonly maxBytes: number; readonly isCurrent: () => boolean; readonly waitForRetirement: () => Promise<void> },
): Promise<TerraStaticLodGiResources> {
  if (!device || !geometry || !Array.isArray(geometry.draws) ||
      !Number.isSafeInteger(geometry.gpuBytes) || geometry.gpuBytes < 0 ||
      !Number.isSafeInteger(options?.maxBytes) || options.maxBytes < 0 ||
      geometry.gpuBytes > options.maxBytes || typeof options.isCurrent !== 'function' ||
      typeof options.waitForRetirement !== 'function') throw new Error('Invalid reduced GI resources or budget');
  if (!Number.isSafeInteger(geometry.totalSampleCount) || geometry.totalSampleCount < 1 || geometry.totalSampleCount > 128) throw new Error('Invalid reduced GI sample count');
  let expectedBytes = 0;
  const keys = new Set<string>();
  for (const draw of geometry.draws) {
    if (!Number.isSafeInteger(draw.sourceDrawIndex) || draw.sourceDrawIndex < 0 || draw.levelIndex !== 1 ||
        !(draw.vertices instanceof Float32Array) || !(draw.indices instanceof Uint32Array) ||
        !(draw.patchIndices instanceof Uint32Array) || draw.indices.length < 3 ||
        draw.indices.length !== draw.triangleCount * 3 || draw.patchIndices.length !== draw.indices.length ||
        draw.vertices.length !== draw.indices.length * 16) throw new Error('Invalid reduced GI draw');
    if (!Number.isSafeInteger(draw.firstSampleIndex) || draw.firstSampleIndex < 1 ||
        draw.firstSampleIndex + draw.triangleCount > geometry.totalSampleCount ||
        draw.vertices.some((value: number) => !Number.isFinite(value))) throw new Error('Invalid reduced GI sample or vertex data');
    for (let i = 0; i < draw.indices.length; i++) {
      if (draw.indices[i] !== i || draw.patchIndices[i] !== draw.firstSampleIndex + Math.floor(i / 3)) {
        throw new Error('Invalid reduced GI sample mapping');
      }
    }
    const key = draw.sourceDrawIndex + ':' + draw.levelIndex;
    if (keys.has(key)) throw new Error('Duplicate reduced GI draw');
    keys.add(key);
    for (const bytes of [draw.vertices.byteLength, draw.indices.byteLength, draw.patchIndices.byteLength]) {
      if (bytes < 1 || bytes > device.limits.maxBufferSize) throw new Error('Reduced GI buffer exceeds device limits');
      expectedBytes += bytes;
    }
  }
  if (!Number.isSafeInteger(expectedBytes) || expectedBytes !== geometry.gpuBytes || expectedBytes > options.maxBytes) {
    throw new Error('Reduced GI resource size changed');
  }
  if (!options.isCurrent()) throw new Error('Reduced GI resource request is stale');
  const buffers: GPUBuffer[] = [];
  const draws: TerraStaticLodGiDrawBuffers[] = [];
  let scopes = 0;
  const cleanup = () => { for (const buffer of buffers) { try { buffer.destroy(); } catch { /* loss */ } } };
  try {
    device.pushErrorScope('out-of-memory'); scopes++;
    device.pushErrorScope('validation'); scopes++;
    const upload = (label: string, data: Float32Array | Uint32Array, usage: GPUBufferUsageFlags): GPUBuffer => {
      const buffer = device.createBuffer({ label, size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
      buffers.push(buffer);
      device.queue.writeBuffer(buffer, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
      return buffer;
    };
    for (const draw of geometry.draws) {
      draws.push(Object.freeze({
        sourceDrawIndex: draw.sourceDrawIndex, levelIndex: draw.levelIndex,
        vertex: upload('Terra LOD GI reduced vertices', draw.vertices, GPUBufferUsage.VERTEX),
        index: upload('Terra LOD GI reduced indices', draw.indices, GPUBufferUsage.INDEX),
        patchIds: upload('Terra LOD GI reduced patch IDs', draw.patchIndices, GPUBufferUsage.VERTEX),
        indexCount: draw.indices.length,
      }));
    }
    const errors: Array<GPUError | null> = [];
    while (scopes > 0) { scopes--; errors.push(await device.popErrorScope()); }
    const error = errors.find(value => value !== null);
    if (error) throw new Error('Reduced GI GPU allocation failed: ' + error.message);
    if (!options.isCurrent()) throw new Error('Reduced GI resource request became stale');
  } catch (error) {
    while (scopes > 0) { scopes--; try { await device.popErrorScope(); } catch { /* continue */ } }
    await options.waitForRetirement();
    cleanup();
    throw error;
  }
  let disposed: Promise<void> | undefined;
  return Object.freeze({
    draws: Object.freeze(draws), gpuBytes: expectedBytes,
    dispose() {
      if (!disposed) disposed = (async () => { await options.waitForRetirement(); cleanup(); })();
      return disposed;
    },
  });
}

export interface TerraStaticCompactLodGiLevelBuffers {
  readonly groupIndex: number; readonly levelIndex: number; readonly indexCount: number;
  readonly vertex: GPUBuffer; readonly index: GPUBuffer; readonly localFaceIds: GPUBuffer;
  /** Storage indexed by the original group instance, not the compacted slot. */
  readonly bases: GPUBuffer;
}
export interface TerraStaticCompactLodGiResources {
  readonly levels: readonly TerraStaticCompactLodGiLevelBuffers[];
  readonly gpuBytes: number;
  dispose(): Promise<void>;
}

/** Allocate a candidate in addition to live legacy buffers; caller owns aggregate budgets. */
export async function createTerraStaticCompactLodGiResources(
  device: GPUDevice, mapping: TerraStaticCompactLodGiMapping,
  options: { readonly maxBytes: number; readonly isCurrent: () => boolean; readonly waitForRetirement: () => Promise<void> },
): Promise<TerraStaticCompactLodGiResources> {
  if (!device?.limits || !mapping || !Array.isArray(mapping.levels) || mapping.levels.length<1 ||
      !Number.isSafeInteger(mapping.totalSampleCount) || mapping.totalSampleCount<1 || mapping.totalSampleCount>128 ||
      !Number.isSafeInteger(options?.maxBytes) || options.maxBytes<0 ||
      typeof options.isCurrent!=='function' || typeof options.waitForRetirement!=='function') {
    throw new Error('Invalid compact GI resources or budget');
  }
  let expectedBytes=0, expectedGroup=0, lastLevel=-1, priorInstances=0;
  const usedIds=new Set<number>();
  for (const level of mapping.levels) {
    if (!Number.isSafeInteger(level.groupIndex) || !Number.isSafeInteger(level.levelIndex) ||
        (lastLevel===-1 && level.groupIndex!==0) ||
        (level.groupIndex===expectedGroup ? level.levelIndex!==lastLevel+1 : level.groupIndex!==expectedGroup+1 || level.levelIndex!==0) ||
        level.levelIndex>1 || !(level.vertices instanceof Float32Array) || !(level.indices instanceof Uint32Array) ||
        !(level.localFaceIds instanceof Uint32Array) || !(level.bases instanceof Uint32Array) ||
        level.indices.length<3 || level.indices.length%3!==0 || level.indexCount!==level.indices.length ||
        level.vertices.length!==level.indices.length*16 || level.localFaceIds.length!==level.indices.length ||
        level.bases.length<1 || level.bases.length>128 || level.vertices.some((value:number)=>!Number.isFinite(value))) {
      throw new Error('Invalid compact GI level');
    }
    if(level.groupIndex!==expectedGroup){expectedGroup=level.groupIndex;lastLevel=-1;priorInstances=0;}
    if(level.levelIndex===1 && level.bases.length!==priorInstances) throw new Error('Compact GI instance count changed across levels');
    if(level.levelIndex===0)priorInstances=level.bases.length;
    lastLevel=level.levelIndex;
    for(let i=0;i<level.indices.length;i++) {
      if(level.indices[i]!==i || level.localFaceIds[i]!==Math.floor(i/3)) throw new Error('Compact GI local face mapping changed');
    }
    const count=level.indices.length/3;
    for(const base of level.bases) {
      if(base+count>mapping.totalSampleCount) throw new Error('Compact GI sample range exceeds output');
      for(let i=0;i<count;i++){const id=base+i;if(usedIds.has(id))throw new Error('Compact GI sample ranges overlap');usedIds.add(id);}
    }
    for(const bytes of [level.vertices.byteLength,level.indices.byteLength,level.localFaceIds.byteLength,level.bases.byteLength]) {
      if(bytes<1 || bytes>device.limits.maxBufferSize) throw new Error('Compact GI buffer exceeds device limits');
      expectedBytes+=bytes;
    }
    if(level.bases.byteLength>device.limits.maxStorageBufferBindingSize) throw new Error('Compact GI bases exceed device binding limit');
  }
  if(usedIds.size!==mapping.totalSampleCount || !Number.isSafeInteger(expectedBytes) ||
      expectedBytes!==mapping.gpuBytes || expectedBytes>options.maxBytes) throw new Error('Compact GI mapping or budget changed');
  if(!options.isCurrent()) throw new Error('Compact GI resource request is stale');
  const buffers:GPUBuffer[]=[],levels:TerraStaticCompactLodGiLevelBuffers[]=[];
  let scopes=0;
  const cleanup=()=>{for(const buffer of buffers){try{buffer.destroy();}catch{/* loss */}}};
  try{
    device.pushErrorScope('out-of-memory');scopes++;
    device.pushErrorScope('validation');scopes++;
    const upload=(label:string,data:Float32Array|Uint32Array,usage:GPUBufferUsageFlags)=>{
      const buffer=device.createBuffer({label,size:data.byteLength,usage:usage|GPUBufferUsage.COPY_DST});
      buffers.push(buffer);device.queue.writeBuffer(buffer,0,data.buffer as ArrayBuffer,data.byteOffset,data.byteLength);return buffer;
    };
    for(const level of mapping.levels)levels.push(Object.freeze({
      groupIndex:level.groupIndex,levelIndex:level.levelIndex,indexCount:level.indexCount,
      vertex:upload('Terra compact LOD GI vertices',level.vertices,GPUBufferUsage.VERTEX),
      index:upload('Terra compact LOD GI indices',level.indices,GPUBufferUsage.INDEX),
      localFaceIds:upload('Terra compact LOD GI local face IDs',level.localFaceIds,GPUBufferUsage.VERTEX),
      bases:upload('Terra compact LOD GI sample bases',level.bases,GPUBufferUsage.STORAGE),
    }));
    const errors:Array<GPUError|null>=[];
    while(scopes>0){scopes--;errors.push(await device.popErrorScope());}
    const error=errors.find(value=>value!==null);
    if(error)throw new Error('Compact GI GPU allocation failed: '+error.message);
    if(!options.isCurrent())throw new Error('Compact GI resource request became stale');
  }catch(error){
    while(scopes>0){scopes--;try{await device.popErrorScope();}catch{/* preserve failure */}}
    await options.waitForRetirement();cleanup();throw error;
  }
  let disposal:Promise<void>|undefined;
  return Object.freeze({levels:Object.freeze(levels),gpuBytes:expectedBytes,
    dispose(){return disposal??=(async()=>{await options.waitForRetirement();cleanup();})();}});
}

