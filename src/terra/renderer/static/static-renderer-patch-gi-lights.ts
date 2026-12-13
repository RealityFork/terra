import {
  packTerraPatchGiPbrDirectLights,
  TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES,
  type TerraPatchGiPbrBridgeFrame,
  type TerraPatchGiPbrLightPacket,
} from '../../gi/patch/patch-gi-pbr-bridge.ts';

export const TERRA_STATIC_RENDERER_PATCH_GI_LIGHTS_MAX_BYTES =
  TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES;

export class TerraStaticRendererPatchGiLightsError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraStaticRendererPatchGiLightsError';
  }
}

export interface TerraStaticRendererPatchGiLightsBinding {
  /** group 3: binding 0 is GI surface output, binding 1 is the bounded light packet. */
  readonly bindGroup: GPUBindGroup;
  readonly disposed: boolean;
  readonly deviceLost: boolean;
  /** Uploads the exact canonical light snapshot used by the matching GI frame. */
  update(frame: TerraPatchGiPbrBridgeFrame): void;
  /** Idempotent; loss cleanup and explicit disposal share ownership. */
  dispose(): void;
}

function errorText(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (error && typeof error === 'object' && 'message' in error) {
    return String((error as { readonly message: unknown }).message);
  }
  return String(error);
}

function destroyOwned(owned: GPUBuffer[]): void {
  while (owned.length > 0) {
    const buffer = owned.pop()!;
    try { buffer.destroy(); } catch { /* best effort after loss or rollback */ }
  }
}

function canonicalPacket(frame: TerraPatchGiPbrBridgeFrame, expectedSurfaceSampleCount?: number): TerraPatchGiPbrLightPacket {
  if (!frame || typeof frame !== 'object' || !frame.giFrame || !frame.rasterScene || !frame.directLights) {
    throw new TerraStaticRendererPatchGiLightsError('bridge frame is incomplete');
  }
  const sampleCount = expectedSurfaceSampleCount ?? frame.rasterScene.patchCount;
  if (!Number.isSafeInteger(frame.rasterScene.patchCount) || frame.rasterScene.patchCount < 1 ||
      frame.rasterScene.patchCount > 128 || !Number.isSafeInteger(sampleCount) ||
      sampleCount < frame.rasterScene.patchCount || sampleCount > 128 ||
      frame.giFrame.patchCount !== frame.rasterScene.patchCount ||
      frame.giFrame.surfaceSampleCount !== sampleCount) {
    throw new TerraStaticRendererPatchGiLightsError('bridge frame does not match the bounded GI patch and surface sample counts');
  }
  if (frame.giFrame.directLights.length > 8) {
    throw new TerraStaticRendererPatchGiLightsError('GI direct-light snapshot exceeds the cap of eight');
  }

  let canonical: TerraPatchGiPbrLightPacket;
  try {
    canonical = packTerraPatchGiPbrDirectLights(frame.giFrame.directLights);
  } catch (error) {
    throw new TerraStaticRendererPatchGiLightsError('GI direct-light snapshot is invalid: ' + errorText(error), { cause: error });
  }
  const supplied = frame.directLights;
  if (supplied.count !== canonical.count || supplied.abiVersion !== canonical.abiVersion ||
      supplied.byteLength !== canonical.byteLength ||
      !(supplied.data instanceof Float32Array) || supplied.data.length !== canonical.data.length ||
      supplied.data.byteLength > TERRA_STATIC_RENDERER_PATCH_GI_LIGHTS_MAX_BYTES ||
      supplied.data[1] !== canonical.abiVersion || supplied.data[2] !== canonical.byteLength) {
    throw new TerraStaticRendererPatchGiLightsError('bridge light packet shape does not match its GI snapshot');
  }
  for (let index = 0; index < canonical.data.length; index += 1) {
    if (!Object.is(supplied.data[index], canonical.data[index])) {
      throw new TerraStaticRendererPatchGiLightsError('bridge light packet differs from the canonical GI snapshot');
    }
  }
  return canonical;
}

function uploadPacket(device: GPUDevice, buffer: GPUBuffer, packet: TerraPatchGiPbrLightPacket): void {
  const snapshot = new Float32Array(new ArrayBuffer(packet.data.byteLength));
  snapshot.set(packet.data);
  device.queue.writeBuffer(buffer, 0, snapshot);
}

/**
 * Owns the small group-3 direct-light storage buffer for the standalone static
 * renderer GI path. It does not own the coordinator's surface-output buffer.
 * Call update(frame) and submit the receiver render before the coordinator
 * output can be overwritten by another GI frame.
 */
export async function createTerraStaticRendererPatchGiLightsBinding(
  device: GPUDevice,
  groupLayout: GPUBindGroupLayout,
  initialFrame: TerraPatchGiPbrBridgeFrame,
  options: { readonly surfaceSampleCount?: number } = {},
): Promise<TerraStaticRendererPatchGiLightsBinding> {
  if (!device || !device.limits || !groupLayout) {
    throw new TerraStaticRendererPatchGiLightsError('device and group-3 layout are required');
  }
  const sampleCount = options.surfaceSampleCount ?? initialFrame.rasterScene.patchCount;
  const initialPacket = canonicalPacket(initialFrame, options.surfaceSampleCount);
  const surfaceBuffer = initialFrame.giFrame.surfaceRadianceBuffer;
  const surfaceBytes = sampleCount * 16;
  if (!surfaceBuffer || surfaceBuffer.size < surfaceBytes ||
      surfaceBytes > device.limits.maxStorageBufferBindingSize ||
      TERRA_STATIC_RENDERER_PATCH_GI_LIGHTS_MAX_BYTES > device.limits.maxBufferSize ||
      TERRA_STATIC_RENDERER_PATCH_GI_LIGHTS_MAX_BYTES > device.limits.maxStorageBufferBindingSize ||
      device.limits.maxBindGroups < 4 ||
      device.limits.maxStorageBuffersPerShaderStage < 2) {
    throw new TerraStaticRendererPatchGiLightsError('device limits or GI surface output do not support the bounded group-3 storage bindings');
  }

  const owned: GPUBuffer[] = [];
  let lost = false;
  let lostReason = '';
  let disposed = false;
  let directBuffer: GPUBuffer | undefined;
  let bindGroup: GPUBindGroup | undefined;
  void device.lost.then((info) => {
    lost = true;
    lostReason = info.message || 'device lost';
    destroyOwned(owned);
  }).catch((error) => {
    lost = true;
    lostReason = errorText(error);
    destroyOwned(owned);
  });

  const scopeFilters: GPUErrorFilter[] = [];
  const popPromises: Promise<GPUError | null>[] = [];
  let setupValue: { buffer: GPUBuffer; group: GPUBindGroup } | undefined;
  let syncError: unknown;
  try {
    device.pushErrorScope('validation');
    scopeFilters.push('validation');
    device.pushErrorScope('out-of-memory');
    scopeFilters.push('out-of-memory');
    directBuffer = device.createBuffer({
      label: 'Terra static GI direct-light snapshot',
      size: TERRA_STATIC_RENDERER_PATCH_GI_LIGHTS_MAX_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    owned.push(directBuffer);
    const group = device.createBindGroup({
      label: 'Terra static GI surface and direct-light group',
      layout: groupLayout,
      entries: [
        {
          binding: 0,
          resource: { buffer: surfaceBuffer, offset: 0, size: surfaceBytes },
        },
        {
          binding: 1,
          resource: { buffer: directBuffer, offset: 0, size: TERRA_STATIC_RENDERER_PATCH_GI_LIGHTS_MAX_BYTES },
        },
      ],
    });
    setupValue = { buffer: directBuffer, group };
  } catch (error) {
    syncError = error;
  }

  while (scopeFilters.length > 0) {
    scopeFilters.pop();
    try {
      popPromises.push(device.popErrorScope());
    } catch (error) {
      syncError ??= error;
    }
  }
  const popResults = await Promise.allSettled(popPromises);
  for (const result of popResults) {
    if (result.status === 'rejected') syncError ??= result.reason;
    else if (result.value) syncError ??= result.value;
  }
  if (syncError || !setupValue || lost) {
    destroyOwned(owned);
    throw new TerraStaticRendererPatchGiLightsError(
      lost
        ? 'device lost while creating the GI direct-light binding: ' + lostReason
        : 'could not create the GI direct-light binding: ' + (syncError ? errorText(syncError) : 'no candidate resource'),
      syncError === undefined ? undefined : { cause: syncError },
    );
  }
  directBuffer = setupValue.buffer;
  bindGroup = setupValue.group;
  try {
    uploadPacket(device, directBuffer, initialPacket);
  } catch (error) {
    destroyOwned(owned);
    throw new TerraStaticRendererPatchGiLightsError('initial GI direct-light upload failed: ' + errorText(error), { cause: error });
  }

  const assertActive = (): void => {
    if (disposed) throw new TerraStaticRendererPatchGiLightsError('GI direct-light binding is disposed');
    if (lost) throw new TerraStaticRendererPatchGiLightsError('GI direct-light binding device is lost: ' + lostReason);
  };

  return {
    get bindGroup() { return bindGroup!; },
    get disposed() { return disposed; },
    get deviceLost() { return lost; },
    update(frame) {
      assertActive();
      const expected = frame?.rasterScene?.patchCount === initialFrame.rasterScene.patchCount ? sampleCount : undefined;
      const packet = canonicalPacket(frame, expected);
      if (frame.giFrame.surfaceRadianceBuffer !== surfaceBuffer ||
          frame.rasterScene.patchCount !== initialFrame.rasterScene.patchCount) {
        throw new TerraStaticRendererPatchGiLightsError('GI frame changed the surface output buffer or patch count');
      }
      try {
        uploadPacket(device, directBuffer!, packet);
      } catch (error) {
        throw new TerraStaticRendererPatchGiLightsError('GI direct-light upload failed: ' + errorText(error), { cause: error });
      }
      if (lost || disposed) assertActive();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      bindGroup = undefined;
      destroyOwned(owned);
    },
  };
}
