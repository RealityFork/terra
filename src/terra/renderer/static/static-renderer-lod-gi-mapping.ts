import { prepareTerraPatchGiLodReducedGeometry, type TerraPatchGiLodReducedGeometry } from '../../gi/patch/patch-gi-lod-geometry.ts';
import type { TerraPatchGiSurfaceSample } from '../../gi/patch/patch-diffuse-gi-interpolation.ts';
import type { TerraStaticGpuLodGiReducedGeometry } from './static-renderer-gpu-lod-scene.ts';

export interface TerraStaticLodGiSource {
  readonly identity: object;
  readonly instanceIdentity: object;
  readonly primitiveIdentity: object;
  readonly materialIdentity: object;
  readonly worldMatrix: Float32Array;
  readonly indexCount: number;
}
export interface TerraStaticLodGiSourceRaster {
  readonly source: object;
  readonly raster: { readonly indices: Uint32Array };
}
export interface TerraStaticLodGiMapping<T extends TerraStaticLodGiSourceRaster> {
  readonly geometry: TerraPatchGiLodReducedGeometry;
  readonly sourceDraws: ReadonlyMap<object, T>;
  readonly surfaceSamples: readonly TerraPatchGiSurfaceSample[];
}

/** Validate all source/instance/level identities before allocating reduced streams. */
export function prepareTerraStaticLodGiMapping<T extends TerraStaticLodGiSourceRaster>(
  draws: readonly TerraStaticLodGiSource[], sourceRasters: readonly T[],
  sourceSamples: readonly TerraPatchGiSurfaceSample[], reduced: readonly TerraStaticGpuLodGiReducedGeometry[],
  maxCpuBytes: number,
): TerraStaticLodGiMapping<T> {
  if (!Array.isArray(draws) || !Array.isArray(sourceRasters) || !Array.isArray(sourceSamples) ||
      !Array.isArray(reduced) || draws.length !== sourceRasters.length) throw new Error('LOD GI source mapping is unavailable');
  const sourceIndices = new Map<object, number>(), sourceDraws = new Map<object, T>();
  for (let i = 0; i < draws.length; i++) {
    const draw = draws[i]!;
    if (!draw.identity || sourceIndices.has(draw.identity)) throw new Error('LOD GI source identity changed');
    sourceIndices.set(draw.identity, i);
  }
  for (const raster of sourceRasters) {
    const index = sourceIndices.get(raster.source), source = index === undefined ? undefined : draws[index];
    if (!source || sourceDraws.has(raster.source) || raster.raster.indices.length !== source.indexCount) {
      throw new Error('LOD GI source raster mapping changed');
    }
    sourceDraws.set(raster.source, raster);
  }
  const items = reduced.map(item => {
    const index = sourceIndices.get(item.drawIdentity), draw = index === undefined ? undefined : draws[index];
    if (!draw || index === undefined || draw.instanceIdentity !== item.instanceIdentity ||
        draw.primitiveIdentity !== item.primitiveIdentity || draw.materialIdentity !== item.materialIdentity ||
        item.levelIndex !== 1 || draw.worldMatrix.length !== item.worldMatrix.length ||
        draw.worldMatrix.some((value: number, i: number) => !Object.is(value, item.worldMatrix[i]))) {
      throw new Error('LOD GI reduced identity or transform changed');
    }
    return { sourceDrawIndex:index, levelIndex:item.levelIndex, worldMatrix:item.worldMatrix, vertices:item.vertices, indices:item.indices };
  });
  const geometry = prepareTerraPatchGiLodReducedGeometry(sourceSamples.length, items, { maxBytes:Math.min(maxCpuBytes, 128 * (216 + 256 + 128)) });
  return { geometry, sourceDraws, surfaceSamples:Object.freeze([...sourceSamples, ...geometry.surfaceSamples]) };
}

/** Actual source raster streams, retaining the source-GI triangle sample IDs. */
export interface TerraStaticCompactGiSourceRaster extends TerraStaticLodGiSourceRaster {
  readonly raster: TerraStaticLodGiSourceRaster['raster'] & {
    readonly vertices: Float32Array; readonly patchIndices: Uint32Array;
    readonly firstPatchIndex: number; readonly patchCount: number;
  };
}
export interface TerraStaticCompactLodGiLevel {
  readonly groupIndex: number; readonly levelIndex: number;
  readonly vertices: Float32Array; readonly indices: Uint32Array;
  /** Per expanded corner, shared by every original instance in the group. */
  readonly localFaceIds: Uint32Array;
  /** Indexed by the ORIGINAL group instance, before visibility compaction. */
  readonly bases: Uint32Array;
  readonly indexCount: number;
}
export interface TerraStaticCompactLodGiMapping {
  readonly levels: readonly TerraStaticCompactLodGiLevel[];
  readonly totalSampleCount: number;
  readonly gpuBytes: number;
  readonly logicalBytes: number;
}
interface CompactInputStream {
  readonly vertices: Float32Array; readonly indices: Uint32Array; readonly patchIndices: Uint32Array;
  readonly first: number; readonly count: number;
}
function compactEqualBytes(a: ArrayBufferView, b: ArrayBufferView): boolean {
  if (a.byteLength !== b.byteLength) return false;
  const x=new Uint8Array(a.buffer,a.byteOffset,a.byteLength),y=new Uint8Array(b.buffer,b.byteOffset,b.byteLength);
  return x.every((value,i)=>value===y[i]);
}

/**
 * Repack existing source/reduced streams for compacted draws. The caller must
 * reserve this candidate in addition to all still-live legacy/source buffers.
 */
export function prepareTerraStaticCompactLodGiMapping(
  draws: readonly TerraStaticLodGiSource[],
  mapping: TerraStaticLodGiMapping<TerraStaticCompactGiSourceRaster>,
  groups: readonly { readonly drawIdentities: readonly object[]; readonly levelCount: number }[],
  options: { readonly maxCpuBytes: number; readonly maxGpuBytes: number },
): TerraStaticCompactLodGiMapping {
  const total=mapping?.surfaceSamples?.length, reducedCount=mapping?.geometry?.surfaceSamples?.length;
  if (!Array.isArray(draws) || !Array.isArray(groups) || draws.length<1 || draws.length>128 ||
      groups.length<1 || groups.length>128 || !Number.isSafeInteger(total) || total<1 || total>128 ||
      !Number.isSafeInteger(reducedCount) || reducedCount<0 || reducedCount>=total ||
      !Number.isSafeInteger(options?.maxCpuBytes) || options.maxCpuBytes<0 ||
      !Number.isSafeInteger(options?.maxGpuBytes) || options.maxGpuBytes<0) throw new Error('Invalid compact LOD GI limits');
  const sourceCount=total-reducedCount, drawById=new Map<object,number>(), reducedByIndex=new Map<number, typeof mapping.geometry.draws[number]>();
  for (let i=0;i<draws.length;i++) {
    const draw=draws[i]!;
    if (!draw?.identity || drawById.has(draw.identity)) throw new Error('Compact GI source draw identity changed');
    drawById.set(draw.identity,i);
  }
  for (const reduced of mapping.geometry.draws) {
    if (reduced.levelIndex!==1 || !Number.isSafeInteger(reduced.sourceDrawIndex) || reduced.sourceDrawIndex<0 ||
        reduced.sourceDrawIndex>=draws.length || reducedByIndex.has(reduced.sourceDrawIndex)) throw new Error('Compact GI reduced mapping changed');
    reducedByIndex.set(reduced.sourceDrawIndex,reduced);
  }
  const visited=new Set<object>(), usedIds=new Set<number>();
  const plans:Array<{groupIndex:number;levelIndex:number;streams:CompactInputStream[]}>=[];
  let gpuBytes=0;
  for (let groupIndex=0;groupIndex<groups.length;groupIndex++) {
    const group=groups[groupIndex]!;
    if (!group || !Array.isArray(group.drawIdentities) || group.drawIdentities.length<1 ||
        group.drawIdentities.length>128 || (group.levelCount!==1 && group.levelCount!==2)) throw new Error('Invalid compact GI group');
    let representative:TerraStaticLodGiSource | undefined;
    const indices:number[]=[];
    for (const identity of group.drawIdentities) {
      const index=drawById.get(identity), draw=index===undefined?undefined:draws[index];
      if (!draw || visited.has(identity)) throw new Error('Compact GI group draw identity changed');
      if (representative && (representative.primitiveIdentity!==draw.primitiveIdentity ||
          representative.materialIdentity!==draw.materialIdentity)) throw new Error('Compact GI group material or primitive changed');
      representative ??= draw; visited.add(identity); indices.push(index!);
    }
    for (let levelIndex=0;levelIndex<group.levelCount;levelIndex++) {
      const streams:CompactInputStream[]=[];
      for (const index of indices) {
        const source=draws[index]!, base=mapping.sourceDraws.get(source.identity)?.raster;
        const reduced=reducedByIndex.get(index);
        if ((group.levelCount===2)!==!!reduced || !base) throw new Error('Compact GI level mapping changed');
        const stream:CompactInputStream=levelIndex===0
          ? {vertices:base.vertices,indices:base.indices,patchIndices:base.patchIndices,first:base.firstPatchIndex,count:base.patchCount}
          : {vertices:reduced!.vertices,indices:reduced!.indices,patchIndices:reduced!.patchIndices,first:reduced!.firstSampleIndex,count:reduced!.triangleCount};
        if (!(stream.vertices instanceof Float32Array) || !(stream.indices instanceof Uint32Array) ||
            !(stream.patchIndices instanceof Uint32Array) || !Number.isSafeInteger(stream.count) || stream.count<1 ||
            !Number.isSafeInteger(stream.first) || stream.first<0 || stream.indices.length!==stream.count*3 ||
            stream.patchIndices.length!==stream.indices.length || stream.vertices.length!==stream.indices.length*16 ||
            stream.first+stream.count>(levelIndex===0?sourceCount:total) || (levelIndex===1 && stream.first<sourceCount) ||
            stream.vertices.some(v=>!Number.isFinite(v))) throw new Error('Compact GI stream is invalid');
        for (let i=0;i<stream.indices.length;i++) {
          if (stream.indices[i]!==i || stream.patchIndices[i]!==stream.first+Math.floor(i/3)) throw new Error('Compact GI sample IDs are not contiguous');
        }
        for (let i=0;i<stream.count;i++) {
          const id=stream.first+i;if(usedIds.has(id)) throw new Error('Compact GI sample ranges overlap');usedIds.add(id);
        }
        const first=streams[0];
        if (first && (!compactEqualBytes(first.vertices,stream.vertices) || !compactEqualBytes(first.indices,stream.indices))) {
          throw new Error('Compact GI group geometry differs across instances');
        }
        streams.push(stream);
      }
      const first=streams[0]!;
      gpuBytes+=first.vertices.byteLength+first.indices.byteLength+first.patchIndices.byteLength+streams.length*4;
      if (!Number.isSafeInteger(gpuBytes)) throw new Error('Compact GI resource size overflow');
      plans.push({groupIndex,levelIndex,streams});
    }
  }
  if (visited.size!==draws.length || usedIds.size!==total) throw new Error('Compact GI mapping does not cover every draw and sample');
  const logicalBytes=gpuBytes+plans.length*128+draws.length*64;
  if (!Number.isSafeInteger(logicalBytes) || gpuBytes>options.maxGpuBytes || logicalBytes>options.maxCpuBytes) {
    throw new Error('Compact GI candidate exceeds configured budget');
  }
  const levels=plans.map(plan=>{
    const first=plan.streams[0]!,localFaceIds=new Uint32Array(first.indices.length);
    for(let i=0;i<localFaceIds.length;i++) localFaceIds[i]=Math.floor(i/3);
    return Object.freeze({groupIndex:plan.groupIndex,levelIndex:plan.levelIndex,
      vertices:first.vertices.slice(),indices:first.indices.slice(),localFaceIds,
      bases:Uint32Array.from(plan.streams,s=>s.first),indexCount:first.indices.length});
  });
  return Object.freeze({levels:Object.freeze(levels),totalSampleCount:total,gpuBytes,logicalBytes});
}

