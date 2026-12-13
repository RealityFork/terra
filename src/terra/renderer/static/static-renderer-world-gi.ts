import { createWorldGiSceneSource, type WorldGiSourceDraw } from '../../gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import { planWorldGiSceneSnapshot, snapshotWorldGiScene } from '../../gi/world/geometry/world-gi-bvh-scene-snapshot.ts';
import { createWorldGiBvhGpuOwner } from '../../gi/world/geometry/world-gi-bvh-gpu-owner.ts';
import { snapshotWorldGiUv0, type WorldGiUvSnapshot } from '../../gi/world/world-gi-uv-snapshot.ts';

export type TerraWorldGiBvhStatus = Readonly<{
  state: 'disabled' | 'unavailable' | 'preparing' | 'ready';
  reason: string | null;
  sceneGeneration: number | null;
  excludedBlendDraws: number;
  rangeCount?: number;
}>;

/** Geometry-only experimental owner. No radiance or GI is computed here. */
export function createStaticRendererWorldGi(device: GPUDevice, options: {
  maxBytes: number;
  maxPackedBytes: number;
  sceneReservedBytes: number;
}) {
  const { maxBytes, maxPackedBytes, sceneReservedBytes } = options;
  if (![maxBytes, maxPackedBytes, sceneReservedBytes].every(Number.isSafeInteger) ||
      maxBytes <= 0 || maxPackedBytes <= 0 || maxPackedBytes > 128 * 1024 * 1024 ||
      sceneReservedBytes < 0) {
    throw new RangeError('Invalid world GI BVH logical budget');
  }
  const limits = {
    maxBytes: Math.min(maxBytes, 1024 ** 3), maxNodeBufferBytes: 128 * 1024 * 1024,
    maxTriangles: 32768, maxInstances: 2048,
  };
  let status: TerraWorldGiBvhStatus = { state: 'unavailable', reason: 'No geometry prepared', sceneGeneration: null, excludedBlendDraws: 0 };
  let epoch = 0;
  let pending: Promise<void> | undefined;
  let controller: AbortController | undefined;
  let owner: ReturnType<typeof createWorldGiBvhGpuOwner> | undefined;
  let uvSnapshot: WorldGiUvSnapshot | undefined;
  let sourceSnapshot: Readonly<{source: ReturnType<typeof createWorldGiSceneSource>;sceneGeneration:number}> | undefined;
  let retirement: Promise<void> | undefined;
  let disposed = false;

  function retireOwner(): void {
    if (owner && !pending) {
      const old = owner;
      owner = undefined;
      const task = old.dispose();
      retirement = task;
      void task.then(() => { if (retirement === task) retirement = undefined; }, () => { if (retirement === task) retirement = undefined; });
    }
  }

  function invalidate(): void {
    epoch++;
    uvSnapshot = undefined;
    sourceSnapshot = undefined;
    controller?.abort();
    status = { state: 'unavailable', reason: 'Scene or pose changed', sceneGeneration: null, excludedBlendDraws: 0 };
    retireOwner();
  }

  async function prepare(draws: readonly WorldGiSourceDraw[], generation: number, current: () => boolean, captureUv = false): Promise<void> {
    if (disposed) throw new Error('World GI BVH owner disposed');
    if (pending || retirement || owner) throw new Error('World GI BVH is already prepared or retiring');
    const token = ++epoch;
    controller = new AbortController();
    const signal = controller.signal;
    const isCurrent = () => !disposed && !signal.aborted && token === epoch && current();
    status = { state: 'preparing', reason: null, sceneGeneration: generation, excludedBlendDraws: 0 };
    const task = (async () => {
      let candidate: ReturnType<typeof createWorldGiBvhGpuOwner> | undefined;
      let reservation: { release(): void } | undefined;
      try {
        const source = createWorldGiSceneSource(draws);
        const plan = planWorldGiSceneSnapshot(source, limits);
        if (plan.vertexCount > 65536 || source.geometries.length > 4096) throw new Error('World GI synchronous pack cap exceeded');
        // Reserve retained UV metadata, upload copy, GPU copy, and bounded bounce buffers.
        const uvBytes = captureUv ? plan.vertexCount * 8 + source.geometries.length * 32 : 0;
        // Retain source identity/matrix snapshots for the life of the BVH.
        const sourceBytes = source.instances.length * 256 + source.geometries.length * 128;
        const total = sceneReservedBytes + 262144 + sourceBytes + 3 * uvBytes + plan.workerLogicalBytesUpperBound + 2 * maxPackedBytes;
        if (!Number.isSafeInteger(total) || total > maxBytes) throw new Error('World GI candidate overlap exceeds logical budget');
        const copied = await snapshotWorldGiScene(source, limits, {
          isCurrent, signal, reserve: () => ({ release() {} }),
        });
        reservation = copied.reservation;
        if (!isCurrent()) throw new Error('World GI BVH scene changed');
        candidate = createWorldGiBvhGpuOwner(device, {
          maxBytes, maxPackedBytes, sceneReservedBytes: sceneReservedBytes + 262144 + sourceBytes + 3 * uvBytes, retainSource: () => ({ release() {} }),
        });
        const primitives = [...new Set(draws.filter(draw => draw.alphaMode === 'OPAQUE').map(draw => draw.primitive))];
        let candidateUv: WorldGiUvSnapshot | undefined;
        await candidate.prepare(copied.input, limits, { sceneGeneration: generation, isCurrent, signal,
          ...(captureUv ? { onValidatedSnapshot: snapshot => {
            const entries = source.geometries.map(geometry => ({ geometryId: geometry.geometryId, primitive: primitives[geometry.geometryId]! }));
            candidateUv = snapshotWorldGiUv0(snapshot, entries, { sceneGeneration: generation, maxBytes: uvBytes });
          } } : {}),
        });
        if (!isCurrent()) throw new Error('World GI BVH scene changed');
        owner = candidate;
        candidate = undefined;
        uvSnapshot = candidateUv;
        sourceSnapshot = Object.freeze({source,sceneGeneration:generation});
        status = { state: 'ready', reason: null, sceneGeneration: generation, excludedBlendDraws: source.excludedBlendDraws };
      } catch (error) {
        if (token === epoch && !disposed) status = { state: 'unavailable', reason: error instanceof Error ? error.message : String(error), sceneGeneration: generation, excludedBlendDraws: 0 };
        throw error;
      } finally {
        reservation?.release();
        if (candidate) await candidate.dispose();
      }
    })();
    pending = task;
    try { await task; } finally {
      if (pending === task) pending = undefined;
      if (token !== epoch) retireOwner();
      if (controller?.signal === signal) controller = undefined;
    }
  }
  return {
    get status(): TerraWorldGiBvhStatus { return status; },
    get current() { return owner?.current; },
    get currentUv() { return uvSnapshot; },
    get currentSource() { return sourceSnapshot; },
    prepare, invalidate,
    async dispose(): Promise<void> {
      if (disposed) { await pending?.catch(() => undefined); await retirement; return; }
      disposed = true;
      invalidate();
      await pending?.catch(() => undefined);
      if (owner) { const old = owner; owner = undefined; await old.dispose(); }
      await retirement;
    },
  };
}
