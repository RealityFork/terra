import { createDirectionalShadowMap, type DirectionalShadowMap } from '../../lighting/shadows/directional-shadow.ts';
import { getViewerShadowEligibility, makeViewerDirectionalShadowMatrix, packWorldShadowCasters } from './viewer-shadow.ts';
import type { ViewerPreparedDrawItem } from '../viewer-scene-draw-stage.ts';

export interface ViewerDirectionalShadowState {
  readonly map: DirectionalShadowMap;
  readonly bindGroup: GPUBindGroup;
  readonly casterBuffer: GPUBuffer;
  readonly vertexCount: number;
  readonly matrix: Float32Array;
}

export interface ViewerDirectionalShadowContext {
  readonly terra: { readonly device: GPUDevice } | undefined;
  readonly shadowLayout: GPUBindGroupLayout | undefined;
  readonly shadowUniformBuffer: GPUBuffer | undefined;
  readonly shadowOpaquePipeline: GPURenderPipeline | undefined;
  readonly shadowMirroredPipeline: GPURenderPipeline | undefined;
  readonly shadowDoubleSidedPipeline: GPURenderPipeline | undefined;
  readonly shadowMirroredDoubleSidedPipeline: GPURenderPipeline | undefined;
  readonly drawItems: ViewerPreparedDrawItem[];
  readonly requestSequence: number;
  readonly shadowToggle: HTMLInputElement;
  readonly shadowStatus: HTMLSpanElement;
}

const SHADOW_UNIFORM_BYTES = 96;
const MAX_SHADOW_CASTER_BYTES = 16 * 1024 * 1024;

/** Owns the selected scene's single-map directional shadow resources. */
export function createViewerDirectionalShadowController(
  ctx: ViewerDirectionalShadowContext,
  dependencies?: {
    createCasterBuffer?: (device: GPUDevice, values: Float32Array) => Promise<GPUBuffer>;
    createMap?: typeof createDirectionalShadowMap;
    createReceiverBindGroup?: (device: GPUDevice, layout: GPUBindGroupLayout, map: DirectionalShadowMap) => Promise<GPUBindGroup>;
  },
) {
  let state: ViewerDirectionalShadowState | undefined;
  let generation = 0;
  let enabled = false;
  let unavailable = 'Load a static scene containing OPAQUE geometry to prepare shadows.';
  let disposed = false;
  let retirement = Promise.resolve();
  const pending = new Set<Promise<unknown>>();

async function createScopedShadowCasterBuffer(device: GPUDevice, values: Float32Array): Promise<GPUBuffer> {
  let buffer: GPUBuffer | undefined;
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  let operationError: unknown;
  let failed = false;
  try {
    buffer = device.createBuffer({
      label: 'Terra viewer OPAQUE world-space shadow casters',
      size: values.byteLength,
      usage: GPUBufferUsage.VERTEX,
      mappedAtCreation: true,
    });
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
    buffer.unmap();
  } catch (error) {
    failed = true;
    operationError = error;
  }
  const oomPop = device.popErrorScope();
  const validationPop = device.popErrorScope();
  const [oomError, validationError] = await Promise.all([oomPop, validationPop]);
  if (failed || validationError || oomError) {
    try { buffer?.destroy(); } catch { /* preserve allocation error */ }
    const cause = operationError ?? validationError ?? oomError;
    throw new Error('Directional shadow caster buffer creation failed: ' +
      [validationError, oomError].filter(Boolean).map((error) => error!.message).join('; '), { cause });
  }
  return buffer!;
}

async function createScopedShadowReceiverBindGroup(
  device: GPUDevice,
  layout: GPUBindGroupLayout,
  map: DirectionalShadowMap,
): Promise<GPUBindGroup> {
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  let bindGroup: GPUBindGroup | undefined;
  let operationError: unknown;
  try {
    bindGroup = device.createBindGroup({
      label: 'Terra viewer directional shadow receiver bindings',
      layout,
      entries: [
        { binding: 0, resource: map.depthView },
        { binding: 1, resource: map.comparisonSampler },
      ],
    });
  } catch (error) {
    operationError = error;
  }
  const oomPop = device.popErrorScope();
  const validationPop = device.popErrorScope();
  const [oomError, validationError] = await Promise.all([oomPop, validationPop]);
  if (operationError || oomError || validationError) {
    throw new Error('Directional shadow receiver bind group creation failed: ' +
      [validationError, oomError].filter(Boolean).map((error) => error!.message).join('; '),
      { cause: operationError ?? validationError ?? oomError });
  }
  return bindGroup!;
}

function releaseViewerDirectionalShadow(): Promise<void> {
  generation += 1;
  const previous = state;
  state = undefined;
  enabled = false;
  ctx.shadowToggle.checked = false;
  ctx.shadowToggle.disabled = true;
  const device = ctx.terra?.device;
  // A failure may detach resources while the current encoder is still being recorded.
  // Defer the fence until that synchronous frame has submitted or discarded it.
  const fence = Promise.resolve().then(() => device?.queue.onSubmittedWorkDone());
  const prior = retirement;
  retirement = Promise.allSettled([prior, fence, ...pending]).then(() => {
    try { previous?.casterBuffer.destroy(); } catch { /* cleanup continues */ }
    try { previous?.map.destroy(); } catch { /* cleanup continues */ }
  });
  return retirement;
}

async function prepareViewerDirectionalShadowImpl(
  center: [number, number, number],
  radius: number,
  animated: boolean,
  requestId: number,
): Promise<void> {
  if (disposed) return;
  void releaseViewerDirectionalShadow();
  const setupGeneration = generation;
  if (!ctx.terra || !ctx.shadowLayout || !ctx.shadowUniformBuffer) return;
  if (!ctx.shadowOpaquePipeline || !ctx.shadowMirroredPipeline || !ctx.shadowDoubleSidedPipeline || !ctx.shadowMirroredDoubleSidedPipeline) {
    unavailable = 'Unavailable: directional-shadow pipelines were not created.';
    ctx.shadowStatus.textContent = unavailable;
    return;
  }
  const sceneDrawItems = ctx.drawItems;
  const opaqueItems = sceneDrawItems.filter((item) => item.instance.visible && item.material.alphaMode === 'OPAQUE');
  const eligibility = getViewerShadowEligibility(animated, opaqueItems.length);
  if (eligibility === 'animated') {
    unavailable = 'Unavailable: animated scenes are outside the static shadow subset.';
    ctx.shadowStatus.textContent = unavailable;
    return;
  }
  if (eligibility === 'no-opaque-casters') {
    unavailable = 'Unavailable: this scene has no visible OPAQUE caster geometry.';
    ctx.shadowStatus.textContent = unavailable;
    return;
  }
  let casterBuffer: GPUBuffer | undefined;
  let map: DirectionalShadowMap | undefined;
  try {
    const expectedBytes = opaqueItems.reduce((sum, item) => sum + item.primitive.indices.length * 12, 0);
    if (!Number.isSafeInteger(expectedBytes) || expectedBytes > MAX_SHADOW_CASTER_BYTES) {
      throw new RangeError(`OPAQUE shadow caster data ${expectedBytes} B exceeds the ${MAX_SHADOW_CASTER_BYTES} B preparation cap.`);
    }
    const packed = packWorldShadowCasters(opaqueItems.map((item) => ({
      positions: item.primitive.positions,
      indices: item.primitive.indices,
      worldMatrix: item.instance.node.worldMatrix,
    })));
    const totalFloats = packed.reduce((sum, entry) => sum + entry.positions.length, 0);
    const byteLength = totalFloats * 4;
    if (!Number.isSafeInteger(byteLength) || byteLength <= 0 || byteLength > MAX_SHADOW_CASTER_BYTES) {
      throw new RangeError(`OPAQUE shadow caster data ${byteLength} B exceeds the ${MAX_SHADOW_CASTER_BYTES} B preparation cap.`);
    }
    const worldPositions = new Float32Array(totalFloats);
    let cursor = 0;
    let vertexCount = 0;
    for (const entry of packed) {
      worldPositions.set(entry.positions, cursor);
      cursor += entry.positions.length;
      vertexCount += entry.vertexCount;
    }
    const matrix = makeViewerDirectionalShadowMatrix(center, radius);
    casterBuffer = await (dependencies?.createCasterBuffer ?? createScopedShadowCasterBuffer)(ctx.terra.device, worldPositions);
    map = await (dependencies?.createMap ?? createDirectionalShadowMap)(ctx.terra.device, {
      width: 1024,
      height: 1024,
      depthBias: 2,
      depthBiasSlopeScale: 1.5,
    });
    if (setupGeneration !== generation || requestId !== ctx.requestSequence || ctx.drawItems !== sceneDrawItems) {
      casterBuffer.destroy();
      map.destroy();
      return;
    }
    const bindGroup = await (dependencies?.createReceiverBindGroup ?? createScopedShadowReceiverBindGroup)(ctx.terra.device, ctx.shadowLayout, map);
    if (setupGeneration !== generation || requestId !== ctx.requestSequence || ctx.drawItems !== sceneDrawItems) {
      casterBuffer.destroy();
      map.destroy();
      return;
    }
    const uniforms = new Float32Array(SHADOW_UNIFORM_BYTES / 4);
    uniforms.set(matrix, 0);
    const inverseRootThree = 1 / Math.sqrt(3);
    uniforms.set([inverseRootThree, inverseRootThree, inverseRootThree, 0], 16);
    uniforms.set([4, 3.76, 3.44, 0], 20);
    ctx.terra.device.queue.writeBuffer(ctx.shadowUniformBuffer, 0, uniforms);
    state = { map, bindGroup, casterBuffer, vertexCount, matrix };
    map = undefined;
    casterBuffer = undefined;
    unavailable = '';
    ctx.shadowToggle.disabled = false;
    ctx.shadowStatus.textContent = 'Ready · static OPAQUE geometry; a separate directional light will replace its punctual direct light while enabled.';
  } catch (error) {
    try { casterBuffer?.destroy(); } catch { /* continue cleanup */ }
    try { map?.destroy(); } catch { /* continue cleanup */ }
    if (setupGeneration !== generation || requestId !== ctx.requestSequence || ctx.drawItems !== sceneDrawItems) return;
    unavailable = 'Unavailable: ' + (error instanceof Error ? error.message : String(error));
    ctx.shadowStatus.textContent = unavailable;
  }
}


function prepareViewerDirectionalShadow(center: [number, number, number], radius: number, animated: boolean, requestId: number): Promise<void> {
  const operation = prepareViewerDirectionalShadowImpl(center, radius, animated, requestId);
  pending.add(operation);
  void operation.then(() => pending.delete(operation), () => pending.delete(operation));
  return operation;
}
return {
  prepare: prepareViewerDirectionalShadow, release: releaseViewerDirectionalShadow,
  dispose() { disposed = true; return releaseViewerDirectionalShadow(); },
  get retirement() { return retirement; }, get state() { return state; },
  get enabled() { return enabled; }, set enabled(value: boolean) { enabled = value; },
  get unavailable() { return unavailable; }, set unavailable(value: string) { unavailable = value; },
};
}
