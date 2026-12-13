import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import { ViewerAttributeAwareLodWorkerClient } from '../../viewer/geometry/viewer-attribute-aware-lod-worker.ts';
import type { MixedLodLevel } from './static-renderer-mixed-lod.ts';
import { VERTEX_STRIDE } from './static-renderer-extension-pipelines.ts';
import type { ActiveScene, ProgrammaticMeshGpu } from './static-renderer-state.ts';

type Stream = Float32Array | Float64Array | Uint32Array;

function words(stream: Stream): Uint32Array {
  return new Uint32Array(stream.buffer, stream.byteOffset, stream.byteLength / 4);
}

function equalStream(a: Stream | null, b: Stream | null): boolean {
  if (a === b) return true;
  if (!a || !b || a.byteLength !== b.byteLength) return false;
  const left = words(a), right = words(b);
  for (let i = 0; i < left.length; i++) if (left[i] !== right[i]) return false;
  return true;
}

// The hash only selects a bucket. Verify every decoded stream and its format before reusing a result.
export function mixedGeometryKey(primitive: StaticPrimitive, surface: boolean, uv1Buffer: boolean): string {
  let hash = 2166136261;
  for (const stream of [primitive.positions, primitive.indices]) {
    const data = words(stream);
    for (let i = 0; i < data.length; i++) hash = Math.imul(hash ^ data[i]!, 16777619);
  }
  return [surface, uv1Buffer, primitive.positions.length, primitive.indices.length, hash].join('/');
}

function sameGeometry(a: StaticPrimitive, b: StaticPrimitive): boolean {
  if (a === b) return true;
  if (!equalStream(a.positions, b.positions) || !equalStream(a.normals, b.normals) ||
      !equalStream(a.indices, b.indices)) return false;
  const names = Object.keys(a.attributes);
  if (names.length !== Object.keys(b.attributes).length) return false;
  return names.every(name => {
    const left = a.attributes[name]!, right = b.attributes[name];
    return right && left.count === right.count && left.componentsPerElement === right.componentsPerElement &&
      left.normalized === right.normalized && left.componentType === right.componentType && equalStream(left.values, right.values);
  });
}

interface Entry<T> {
  readonly value: T;
  readonly buffers: readonly GPUBuffer[];
  readonly bytes: number;
  readonly key: string;
  // Each representative aliases a resident scene's immutable source. Drop it when that scene retires.
  readonly sources: Map<ActiveScene, StaticPrimitive>;
}

function createResidentGeometryCache<T>() {
  const buckets = new Map<string, Set<Entry<T>>>();
  let gpuBytes = 0;
  function lookup(key: string, primitive: StaticPrimitive) {
    for (const entry of buckets.get(key) ?? []) {
      const source = entry.sources.values().next().value;
      if (source && sameGeometry(source, primitive)) return entry;
    }
  }
  return {
    lookup,
    get gpuBytes() { return gpuBytes; },
    open(scene: ActiveScene) {
      const owned = new Set<Entry<T>>();
      const releasePrevious = scene.releaseMixedGeometry;
      scene.releaseMixedGeometry = () => {
        for (const entry of owned) {
          entry.sources.delete(scene);
          if (entry.sources.size) continue;
          for (const buffer of entry.buffers) buffer.destroy();
          gpuBytes -= entry.bytes;
          const bucket = buckets.get(entry.key)!;
          bucket.delete(entry);
          if (!bucket.size) buckets.delete(entry.key);
        }
        owned.clear();
        releasePrevious?.();
      };
      function retain(entry: Entry<T>, primitive: StaticPrimitive) {
        owned.add(entry);
        entry.sources.set(scene, primitive);
        return entry.value;
      }
      return {
        retain,
        find(key: string, primitive: StaticPrimitive) {
          const entry = lookup(key, primitive);
          if (entry) return retain(entry, primitive);
        },
        insert(key: string, primitive: StaticPrimitive, value: T, buffers: readonly GPUBuffer[], bytes: number) {
          let bucket = buckets.get(key);
          if (!bucket) buckets.set(key, bucket = new Set());
          const entry = { key, value, buffers, bytes, sources: new Map<ActiveScene, StaticPrimitive>() };
          retain(entry, primitive);
          bucket.add(entry);
          gpuBytes += bytes;
        },
      };
    },
  };
}

export function createMixedLodCache() {
  const levels = createResidentGeometryCache<{ levels: readonly MixedLodLevel[]; bounds: readonly number[] }>();
  return { worker: new ViewerAttributeAwareLodWorkerClient(), levels };
}

export type MixedLodCache = ReturnType<typeof createMixedLodCache>;

type SourceBuffers = Omit<ProgrammaticMeshGpu, 'primitive'>;

export function createMixedSourceCache() {
  const pool = createResidentGeometryCache<SourceBuffers>();
  return {
    get gpuBytes() { return pool.gpuBytes; },
    // The scene owner serializes planning, upload, publication and retirement. Borrowed buffers stay
    // resident throughout candidate construction, including rollback before ownership is transferred.
    plan(primitives: readonly StaticPrimitive[], uv1: boolean) {
      type Planned = { key: string; primitive: StaticPrimitive; hit?: Entry<SourceBuffers>; packed?: SourceBuffers };
      const meshes = new Map<Float32Array, Planned>();
      const local = new Map<string, Planned[]>();
      let borrowedBytes = 0;
      for (const primitive of primitives) {
        if (meshes.has(primitive.positions)) continue;
        const key = mixedGeometryKey(primitive, false, uv1);
        let bucket = local.get(key);
        if (!bucket) local.set(key, bucket = []);
        const identical = bucket.find(plan => sameGeometry(plan.primitive, primitive));
        if (identical) {
          meshes.set(primitive.positions, identical);
          borrowedBytes += primitive.positions.length / 3 * (VERTEX_STRIDE + (uv1 ? 8 : 0)) + primitive.indices.byteLength;
          continue;
        }
        const hit = pool.lookup(key, primitive);
        const plan = { key, primitive, hit };
        bucket.push(plan);
        meshes.set(primitive.positions, plan);
        borrowedBytes += hit?.bytes ?? 0;
      }
      return {
        borrowedBytes,
        get(primitive: StaticPrimitive) {
          const plan = meshes.get(primitive.positions)!;
          return plan.hit?.value ?? plan.packed;
        },
        staged(primitive: StaticPrimitive, buffers: SourceBuffers) { meshes.get(primitive.positions)!.packed = buffers; },
        attach(scene: ActiveScene) {
          const lease = pool.open(scene);
          const transferred = new Set<GPUBuffer>();
          const visited = new Set<Float32Array>();
          const adopted = new Set<Planned>();
          let logicalBytes = 0;
          for (const draw of scene.draws) {
            const primitive = draw.primitive;
            if (visited.has(primitive.positions)) continue;
            visited.add(primitive.positions);
            const plan = meshes.get(primitive.positions)!;
            const { key, hit } = plan;
            logicalBytes += draw.vertex.size + draw.index.size + (draw.uv1Vertex?.size ?? 0);
            if (adopted.has(plan)) continue;
            adopted.add(plan);
            if (hit) {
              lease.retain(hit, primitive);
            } else {
              const { vertex, index, uv1Vertex, indexCount } = draw;
              const buffers = uv1Vertex ? [vertex, index, uv1Vertex] : [vertex, index];
              const bytes = buffers.reduce((sum, buffer) => sum + buffer.size, 0);
              lease.insert(key, primitive, { vertex, index, uv1Vertex, indexCount }, buffers, bytes);
              for (const buffer of buffers) transferred.add(buffer);
            }
          }
          // Until adoption, failed new uploads stay in scene.buffers for ordinary fenced retirement.
          let output = 0;
          for (const buffer of scene.buffers) if (!transferred.has(buffer)) scene.buffers[output++] = buffer;
          scene.buffers.length = output;
          return logicalBytes;
        },
      };
    },
  };
}

export type MixedSourceGeometryPlan = ReturnType<ReturnType<typeof createMixedSourceCache>['plan']>;
