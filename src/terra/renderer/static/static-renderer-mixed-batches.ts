import type { TerraStaticDirectionalShadowResources } from './static-renderer-directional-shadow.ts';
import { DEPTH_FORMAT } from './static-renderer-extension-pipelines.ts';
import { usesExtendedDirectMaterial } from './static-renderer-frame-input.ts';
import type { StaticRendererInstancedLodPipelines } from './static-renderer-instanced-lod-pipeline.ts';
import type { DrawPrimitive } from './static-renderer-state.ts';
import { createMixedSceneFrustum, type MixedFrustumBatch } from './static-renderer-mixed-frustum.ts';

export interface MixedColorBundleState {
  readonly format: GPUTextureFormat;
  readonly scene: GPUBindGroup;
  readonly lights?: GPUBindGroup;
  readonly display?: boolean;
}

export interface MixedSceneBatchPipelines {
  readonly standard: StaticRendererInstancedLodPipelines;
  readonly instanceMaterials?: boolean;
  readonly bounded?: StaticRendererInstancedLodPipelines;
}

export function createMixedSceneBatches(
  device: GPUDevice, capacity: number, pipelines: MixedSceneBatchPipelines, modelStride: number, gpuFrustumCulling?: true, pixelTolerance?: number,
  availableGpuBytes: () => number = () => Infinity,
) {
  const frustum = gpuFrustumCulling ? createMixedSceneFrustum(device, capacity, modelStride, pipelines.standard.modelLayout, pixelTolerance, pipelines.standard.instanceSlotBuffer !== undefined) : undefined;
  const slotMap = new Uint32Array(capacity);
  const ids = new WeakMap<object, number>();
  let nextId = 0;
  let mapBuffer: GPUBuffer | undefined;
  let binding: GPUBindGroup | undefined;
  let batches: readonly MixedFrustumBatch[] = [];
  let cached: { state: MixedColorBundleState; bundle: GPURenderBundle; count: number } | undefined;
  let rebuild = true;
  let allOpaque = false;
  const directDraws: DrawPrimitive[] = [];
  let deniedBudget: number | undefined;

  function id(resource: object | undefined): number {
    if (!resource) return 0;
    const current = ids.get(resource);
    if (current !== undefined) return current;
    const assigned = ++nextId;
    ids.set(resource, assigned);
    return assigned;
  }

  // Material variants can share source buffers but have different prepared LOD chains.
  const lodKeys = new WeakMap<object, string>();
  function lodKey(lod: DrawPrimitive['mixedLod']): string {
    if (!lod || !frustum) return '';
    let key = lodKeys.get(lod);
    if (key === undefined) {
      key = [lod.bounds.join(','), ...lod.levels.map(level => [id(level.vertex), id(level.index),
        id(level.uv1Vertex), level.indexCount, level.indexFormat, level.objectSpaceErrorBound].join(':'))].join('|');
      lodKeys.set(lod, key);
    }
    return key;
  }

  function prepareBatches(draws: readonly DrawPrimitive[]): void {
    directDraws.length = 0;
    const groups = new Map<string, { source: DrawPrimitive; slots: number[] }>();
    for (const draw of draws) {
      if (draw.blend || draw.transmission || usesExtendedDirectMaterial(draw)) {
        directDraws.push(draw);
        continue;
      }
      const packed = pipelines.instanceMaterials && draw.mixedUntexturedOpaque;
      const key = [id(draw.vertex), id(draw.index), id(draw.uv1Vertex), packed ? 0 : id(draw.materialGroup),
        draw.indexCount, Number(draw.doubleSided), Number(draw.preparedModelMirrored), Number(draw.mixedUntexturedOpaque),
        lodKey(draw.mixedLod)].join('/');
      let group = groups.get(key);
      if (group === undefined) {
        group = { source: draw, slots: [] };
        groups.set(key, group);
      }
      group.slots.push(draw.mixedModelSlot!);
    }
    let first = 0;
    batches = Array.from(groups.values(), ({ source, slots }) => {
      slotMap.set(slots, first);
      const batch = { source, first, count: slots.length };
      first += slots.length;
      return batch;
    });
    if (first) device.queue.writeBuffer(mapBuffer!, 0, slotMap.buffer, 0, first * Uint32Array.BYTES_PER_ELEMENT);
    allOpaque = directDraws.length === 0 && batches.length > 0 && batches.every(({ source }) => source.mixedUntexturedOpaque);
    deniedBudget = undefined;
    if (frustum) {
      const budget = availableGpuBytes();
      if (!frustum.setBatches(batches, budget)) deniedBudget = budget;
    }
    rebuild = false;
  }

  return {
    get supportsOpaqueDisplay() { return allOpaque && !!pipelines.standard.displayOpaque && (!pipelines.bounded || !!pipelines.bounded.displayOpaque); },
    get directDraws(): readonly DrawPrimitive[] { return directDraws; },
    get gpuBytes() { return slotMap.byteLength + (frustum?.gpuBytes ?? 0); },
    cpuBytes: slotMap.byteLength + (frustum?.cpuBytes ?? 0),

    // This runs inside the mixed scene model owner's error scopes.
    prepare(modelBuffer: GPUBuffer) {
      mapBuffer = device.createBuffer({ label: 'Terra mixed scene instance indices', size: slotMap.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | (pipelines.standard.instanceSlotBuffer !== undefined ? GPUBufferUsage.VERTEX : 0) });
      binding = device.createBindGroup({ label: 'Terra mixed scene instanced model binding', layout: pipelines.standard.modelLayout,
        entries: [{ binding: 0, resource: { buffer: modelBuffer } }, { binding: 1, resource: { buffer: mapBuffer } }] });
      frustum?.prepare(modelBuffer, mapBuffer);
    },

    invalidate() { rebuild = true; cached = undefined; },
    invalidateModels() { frustum?.invalidateModels(); },

    prepareFrame(encoder: GPUCommandEncoder, draws: readonly DrawPrimitive[], matrix: Float32Array, width: number, height: number): boolean {
      if (!binding) return false;
      if (rebuild || (deniedBudget !== undefined && availableGpuBytes() !== deniedBudget)) prepareBatches(draws);
      return batches.length > 0 && (frustum?.encode(encoder, matrix, width, height) ?? false);
    },

    markSubmitted() { frustum?.markSubmitted(); },

    /** Return the number of submissions, or undefined when the direct recorder is required. */
    draw(pass: GPURenderPassEncoder, bounded: boolean, culled: boolean,
      shadow?: TerraStaticDirectionalShadowResources, state?: MixedColorBundleState,
    ): number | undefined {
      if (!binding || !batches.length) return undefined;
      const variants = bounded ? pipelines.bounded : pipelines.standard;
      const receivers = shadow?.uv1CompactPipelines ?? shadow?.compactPipelines;
      if (!variants || (shadow && !receivers)) return undefined;
      // The color pass restores scene and light bindings for any direct draws after the bundle.
      let recorder: GPURenderBundleEncoder | undefined;
      if (state && culled && !shadow && device.createRenderBundleEncoder) {
        if (cached && cached.state.scene === state.scene && cached.state.lights === state.lights && cached.state.format === state.format) {
          pass.executeBundles([cached.bundle]);
          return cached.count;
        }
        recorder = device.createRenderBundleEncoder({ label: 'Terra mixed color commands',
          colorFormats: [state.format], depthStencilFormat: DEPTH_FORMAT });
        recorder.setBindGroup(0, state.scene);
        if (state.lights) recorder.setBindGroup(3, state.lights);
      }
      const commands = recorder ?? pass;
      if (!culled) commands.setBindGroup(2, binding);
      let commandCount = 0;
      for (const [batch, { source, first, count }] of batches.entries()) {
        const mirrored = source.preparedModelMirrored;
        const pbr = state?.display ? variants.displayOpaque! :
          source.mixedUntexturedOpaque ? variants.untexturedOpaque ?? variants : variants;
        const pipeline = receivers ? receivers[Number(!!mirrored) + 2 * Number(source.doubleSided)]! : source.doubleSided
          ? (mirrored ? pbr.doubleSidedMirrored : pbr.doubleSided)
          : (mirrored ? pbr.mirrored : pbr.normal);
        commands.setPipeline(pipeline);
        commands.setBindGroup(1, source.materialGroup);
        const slotBuffer = !receivers && source.mixedUntexturedOpaque ? variants.instanceSlotBuffer : undefined;
        if (!culled && slotBuffer !== undefined) commands.setVertexBuffer(slotBuffer, mapBuffer!);
        const levels = culled ? source.mixedLod?.levels ?? [source] : [source];
        for (const [level, geometry] of levels.entries()) {
          commands.setVertexBuffer(0, geometry.vertex);
          if (geometry.uv1Vertex) commands.setVertexBuffer(1, geometry.uv1Vertex);
          commands.setIndexBuffer(geometry.index, 'indexFormat' in geometry ? geometry.indexFormat : 'uint32');
          if (culled) frustum!.draw(commands, batch, level, slotBuffer);
          else commands.drawIndexed(source.indexCount, count, 0, 0, first);
          commandCount++;
        }
      }
      if (recorder && state) {
        const bundle = recorder.finish();
        pass.executeBundles([bundle]);
        cached = { state, bundle, count: commandCount };
      }
      return commandCount;
    },

    drawShadowCasters(pass: GPURenderPassEncoder, shadow: TerraStaticDirectionalShadowResources): number | undefined {
      const casters = shadow.compactCasterPipelines;
      if (!casters || !binding || !batches.length) return undefined;
      pass.setBindGroup(2, binding);
      for (const { source, first, count } of batches) {
        const variant = Number(!!source.preparedModelMirrored) + 2 * Number(source.doubleSided) + 4 * Number(!!source.mixedMask);
        pass.setPipeline(casters[variant]!);
        pass.setBindGroup(1, source.materialGroup);
        pass.setVertexBuffer(0, source.vertex);
        if (source.uv1Vertex) pass.setVertexBuffer(1, source.uv1Vertex);
        pass.setIndexBuffer(source.index, 'uint32');
        pass.drawIndexed(source.indexCount, count, 0, 0, first);
      }
      return batches.length;
    },

    dispose() {
      cached = undefined;
      frustum?.dispose();
      mapBuffer?.destroy();
      mapBuffer = undefined;
      binding = undefined;
      directDraws.length = 0;
      batches = [];
      rebuild = true;
    },
  };
}
