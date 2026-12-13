import {
  assertTerraViewerMaterialUniformAbi,
  createTerraViewerMaterialUniformBindingEntry,
  TERRA_VIEWER_MATERIAL_ABI_224_ID,
  type TerraViewerMaterialUniformAbi,
} from './viewer-material-uniform-abi.ts';

export const TERRA_VIEWER_NORMAL_OCCLUSION_MATERIAL_FLOATS = 56;
export const TERRA_VIEWER_BASE_MATERIAL_FLOATS = 40;
export const TERRA_VIEWER_NORMAL_OCCLUSION_ROWS_FLOATS = 16;

const normalOcclusionLayouts = new WeakMap<GPUBindGroupLayout, GPUDevice>();

/** Create the exact 224-byte material bind-group layout used by the opt-in shader. */
export function createTerraViewerNormalOcclusionMaterialBindGroupLayout(device: GPUDevice): GPUBindGroupLayout {
  const layout = device.createBindGroupLayout({
    label: 'Terra viewer 224-byte normal/occlusion material bindings',
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 224 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 8, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 10, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  });
  normalOcclusionLayouts.set(layout, device);
  return layout;
}

export class TerraViewerMaterialUniformOwnerError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraViewerMaterialUniformOwnerError'; }
}

export interface TerraViewerNormalOcclusionMaterialOwner {
  readonly abi: TerraViewerMaterialUniformAbi;
  readonly layout: GPUBindGroupLayout;
  readonly buffer: GPUBuffer;
  readonly isDisposed: boolean;
  update(payload: Float32Array): void;
  createBindGroup(textureAndSamplerEntries: readonly GPUBindGroupEntry[]): Promise<GPUBindGroup>;
  dispose(): void;
}

export function disposeTerraViewerNormalOcclusionMaterialOwners(
  owners: Set<TerraViewerNormalOcclusionMaterialOwner>,
): void {
  for (const owner of owners) owner.dispose();
  owners.clear();
}

function snapshotPayload(payload: Float32Array, expectedFloats: number, label: string): Float32Array<ArrayBuffer> {
  if (!(payload instanceof Float32Array) || Object.getPrototypeOf(payload) !== Float32Array.prototype) {
    throw new TerraViewerMaterialUniformOwnerError(label + ' must be a plain Float32Array');
  }
  if (!(payload.buffer instanceof ArrayBuffer)) {
    throw new TerraViewerMaterialUniformOwnerError(label + ' cannot use SharedArrayBuffer storage');
  }
  if (payload.length !== expectedFloats || payload.byteLength !== expectedFloats * 4) {
    throw new TerraViewerMaterialUniformOwnerError(
      label + ' must contain exactly ' + expectedFloats + ' Float32 values (' + expectedFloats * 4 + ' bytes)',
    );
  }
  const copy = new Float32Array(expectedFloats);
  Float32Array.prototype.set.call(copy, payload);
  if (!copy.every(Number.isFinite)) {
    throw new TerraViewerMaterialUniformOwnerError(label + ' values must all be finite Float32 numbers');
  }
  return copy;
}

/** Join the baseline 160-byte material fields and four independently packed UV rows. */
export function packTerraViewerNormalOcclusionMaterialPayload(
  baseMaterial: Float32Array,
  normalOcclusionRows: Float32Array,
): Float32Array {
  const base = snapshotPayload(baseMaterial, TERRA_VIEWER_BASE_MATERIAL_FLOATS, 'base material payload');
  const rows = snapshotPayload(normalOcclusionRows, TERRA_VIEWER_NORMAL_OCCLUSION_ROWS_FLOATS, 'normal/occlusion UV rows');
  const packed = new Float32Array(TERRA_VIEWER_NORMAL_OCCLUSION_MATERIAL_FLOATS);
  packed.set(base, 0);
  packed.set(rows, TERRA_VIEWER_BASE_MATERIAL_FLOATS);
  return packed;
}

function assertLive(deviceLost: boolean, disposed: boolean): void {
  if (disposed) throw new TerraViewerMaterialUniformOwnerError('material uniform owner is disposed');
  if (deviceLost) throw new TerraViewerMaterialUniformOwnerError('WebGPU device was lost');
}

function destroyNoThrow(buffer: GPUBuffer): void {
  try { buffer.destroy(); } catch { /* A lost device can invalidate buffer handles. */ }
}

function errorText(errors: readonly (GPUError | null)[]): string {
  return errors.filter((error): error is GPUError => error !== null).map(error => error.message).join('; ');
}

/** Pop every requested scope synchronously in LIFO order before awaiting any result. */
function popErrorScopesLifo(device: GPUDevice, count: number): Promise<(GPUError | null)[]> {
  const pending: Promise<GPUError | null>[] = [];
  for (let index = 0; index < count; index += 1) {
    try {
      pending.push(device.popErrorScope());
    } catch (error) {
      pending.push(Promise.reject(error));
    }
  }
  return Promise.all(pending);
}

/**
 * Owns the exact 224-byte material UBO and matching texture/sampler bind-group
 * layout for the normal+occlusion UV shader composer. It does not own caller
 * textures or samplers. Updates snapshot the caller payload before queue writes.
 */
export async function createTerraViewerNormalOcclusionMaterialOwner(
  device: GPUDevice,
  composedShader: string,
  initialPayload: Float32Array,
  label = 'Terra normal/occlusion material',
  sharedLayout?: GPUBindGroupLayout,
): Promise<TerraViewerNormalOcclusionMaterialOwner> {
  const abi = assertTerraViewerMaterialUniformAbi(composedShader, TERRA_VIEWER_MATERIAL_ABI_224_ID);
  if (sharedLayout && normalOcclusionLayouts.get(sharedLayout) !== device) {
    throw new TerraViewerMaterialUniformOwnerError(
      'shared layout must be a 224-byte normal/occlusion layout created for this device',
    );
  }
  const initial = snapshotPayload(initialPayload, TERRA_VIEWER_NORMAL_OCCLUSION_MATERIAL_FLOATS, 'initial material payload');
  if (initial.byteLength !== abi.byteLength) {
    throw new TerraViewerMaterialUniformOwnerError('224-byte ABI and material payload length disagree');
  }
  let disposed = false;
  let deviceLost = false;
  let buffer: GPUBuffer | undefined;
  let layout: GPUBindGroupLayout | undefined;
  let bufferDestroyed = false;
  const destroyOwnedBuffer = (): void => {
    if (bufferDestroyed || !buffer) return;
    bufferDestroyed = true;
    const previousBuffer = buffer;
    buffer = undefined;
    destroyNoThrow(previousBuffer);
  };
  void device.lost.then(() => {
    deviceLost = true;
    destroyOwnedBuffer();
  });

  // Stack both scopes synchronously and pop LIFO; deferred validation/OOM is
  // observed before the resource is handed to its caller.
  let pushedScopes = 0;
  try {
    device.pushErrorScope('out-of-memory');
    pushedScopes += 1;
    device.pushErrorScope('validation');
    pushedScopes += 1;
    layout = sharedLayout ?? createTerraViewerNormalOcclusionMaterialBindGroupLayout(device);
    buffer = device.createBuffer({
      label: label + ' uniform buffer (224 bytes)',
      size: abi.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, initial);
  } catch (error) {
    const pending = popErrorScopesLifo(device, pushedScopes);
    try { await pending; } catch { /* Preserve the synchronous setup failure. */ }
    destroyOwnedBuffer();
    throw error;
  }
  let validationError: GPUError | null;
  let memoryError: GPUError | null;
  const popped = popErrorScopesLifo(device, pushedScopes);
  pushedScopes = 0;
  try {
    [validationError, memoryError] = await popped;
  } catch (error) {
    destroyOwnedBuffer();
    throw new TerraViewerMaterialUniformOwnerError(
      label + ' error-scope check failed: ' + (error instanceof Error ? error.message : String(error)),
    );
  }
  if (validationError || memoryError) {
    destroyOwnedBuffer();
    throw new TerraViewerMaterialUniformOwnerError(
      label + ' resource setup failed: ' + errorText([validationError, memoryError]),
    );
  }
  await Promise.resolve();
  if (deviceLost || !buffer || !layout) {
    destroyOwnedBuffer();
    throw new TerraViewerMaterialUniformOwnerError(label + ' device was lost during resource setup');
  }

  const ownedBuffer = buffer;
  const ownedLayout = layout;
  const owner: TerraViewerNormalOcclusionMaterialOwner = {
    abi,
    layout: ownedLayout,
    buffer: ownedBuffer,
    get isDisposed() { return disposed || deviceLost; },
    update(payload: Float32Array): void {
      assertLive(deviceLost, disposed);
      const snapshot = snapshotPayload(payload, TERRA_VIEWER_NORMAL_OCCLUSION_MATERIAL_FLOATS, 'material payload');
      if (snapshot.byteLength !== abi.byteLength) {
        throw new TerraViewerMaterialUniformOwnerError('material payload does not match the 224-byte shader ABI');
      }
      device.queue.writeBuffer(ownedBuffer, 0, snapshot);
    },
    async createBindGroup(textureAndSamplerEntries: readonly GPUBindGroupEntry[]): Promise<GPUBindGroup> {
      assertLive(deviceLost, disposed);
      if (!Array.isArray(textureAndSamplerEntries) || textureAndSamplerEntries.length !== 10) {
        throw new TerraViewerMaterialUniformOwnerError('material bind group requires exactly ten texture/sampler entries');
      }
      const seen = new Set<number>();
      for (const entry of textureAndSamplerEntries) {
        if (!entry || !Number.isInteger(entry.binding) || entry.binding < 1 || entry.binding > 10 || seen.has(entry.binding)) {
          throw new TerraViewerMaterialUniformOwnerError('texture/sampler entries must uniquely cover bindings 1 through 10');
        }
        seen.add(entry.binding);
      }
      if (seen.size !== 10) throw new TerraViewerMaterialUniformOwnerError('texture/sampler entries must cover bindings 1 through 10');
      let group: GPUBindGroup;
      let pushedScopes = 0;
      try {
        device.pushErrorScope('out-of-memory');
        pushedScopes += 1;
        device.pushErrorScope('validation');
        pushedScopes += 1;
        group = device.createBindGroup({
          label: label + ' material resources',
          layout: ownedLayout,
          entries: [
            createTerraViewerMaterialUniformBindingEntry(composedShader, ownedBuffer),
            ...textureAndSamplerEntries,
          ],
        });
      } catch (error) {
        try { await popErrorScopesLifo(device, pushedScopes); } catch { /* Keep the synchronous WebGPU error. */ }
        throw error;
      }
      const popped = popErrorScopesLifo(device, pushedScopes);
      let bindGroupErrors: (GPUError | null)[];
      try {
        bindGroupErrors = await popped;
      } catch (error) {
        throw new TerraViewerMaterialUniformOwnerError(
          label + ' bind-group error-scope check failed: ' + (error instanceof Error ? error.message : String(error)),
        );
      }
      assertLive(deviceLost, disposed);
      if (bindGroupErrors.some(Boolean)) {
        throw new TerraViewerMaterialUniformOwnerError(
          label + ' bind-group resource setup failed: ' + errorText(bindGroupErrors),
        );
      }
      return group;
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      destroyOwnedBuffer();
    },
  };
  return owner;
}
