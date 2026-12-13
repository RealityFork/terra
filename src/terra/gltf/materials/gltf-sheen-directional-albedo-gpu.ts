import {
  TerraGltfSheenDirectionalAlbedoLut,
  TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY,
} from './gltf-sheen-directional-albedo-lut.ts';

const STORAGE = 0x80;
const COPY_DST = 0x08;
const TEXTURE_BINDING = 0x04;
const TEXTURE_COPY_DST = 0x02;
const MAX_TERRA_GLTF_SHEEN_LUT_GPU_BYTES = 128 * 1024;

export class TerraGltfSheenDirectionalAlbedoGpuError extends Error {
  constructor(message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = 'TerraGltfSheenDirectionalAlbedoGpuError';
  }
}

export interface TerraGltfSheenDirectionalAlbedoGpuResources {
  readonly texture: GPUTexture;
  readonly textureView: GPUTextureView;
  readonly noVAxisBuffer: GPUBuffer;
  readonly roughnessAxisBuffer: GPUBuffer;
  readonly width: number;
  readonly height: number;
  readonly textureByteLength: number;
  readonly axisByteLength: number;
  readonly totalByteLength: number;
  readonly disposed: boolean;
  /** Idempotent; resources are also disposed automatically when the device is lost. */
  dispose(): void;
}

/** Bind the uploaded directional-albedo texture and its explicit axes. */
export function terraGltfSheenDirectionalAlbedoWgsl(group: number, firstBinding: number): string {
  return `
struct TerraSheenAxis { values: array<f32>, };
@group(${group}) @binding(${firstBinding}) var terraSheenAlbedoTexture: texture_2d<f32>;
@group(${group}) @binding(${firstBinding + 1}) var<storage, read> terraSheenNoVAxis: TerraSheenAxis;
@group(${group}) @binding(${firstBinding + 2}) var<storage, read> terraSheenRoughnessAxis: TerraSheenAxis;

fn terraSheenAxisValue(roughness: bool, index: u32) -> f32 {
  if (roughness) { return terraSheenRoughnessAxis.values[index]; }
  return terraSheenNoVAxis.values[index];
}

fn terraSheenAxisBracket(
  roughness: bool,
  count: u32,
  coordinate: f32,
) -> vec3<f32> {
  if (coordinate <= terraSheenAxisValue(roughness, 0u)) { return vec3<f32>(0.0, 0.0, 0.0); }
  let last = count - 1u;
  if (coordinate >= terraSheenAxisValue(roughness, last)) {
    let index = f32(last);
    return vec3<f32>(index, index, 0.0);
  }
  var lower = 0u;
  var upper = last;
  loop {
    if (upper - lower <= 1u) { break; }
    let middle = (lower + upper) / 2u;
    if (coordinate < terraSheenAxisValue(roughness, middle)) { upper = middle; }
    else { lower = middle; }
  }
  let lowValue = terraSheenAxisValue(roughness, lower);
  let highValue = terraSheenAxisValue(roughness, upper);
  let amount = (coordinate - lowValue) / (highValue - lowValue);
  return vec3<f32>(f32(lower), f32(upper), amount);
}

fn terraSampleSheenDirectionalAlbedo(noVInput: f32, roughnessInput: f32) -> f32 {
  let noV = clamp(noVInput, 0.0, 1.0);
  let roughness = clamp(roughnessInput, 0.0, 1.0);
  let x = terraSheenAxisBracket(
    false, arrayLength(&terraSheenNoVAxis.values), noV);
  let y = terraSheenAxisBracket(
    true, arrayLength(&terraSheenRoughnessAxis.values), roughness);
  let q00 = textureLoad(terraSheenAlbedoTexture, vec2<i32>(i32(x.x), i32(y.x)), 0).x;
  let q10 = textureLoad(terraSheenAlbedoTexture, vec2<i32>(i32(x.y), i32(y.x)), 0).x;
  let q01 = textureLoad(terraSheenAlbedoTexture, vec2<i32>(i32(x.x), i32(y.y)), 0).x;
  let q11 = textureLoad(terraSheenAlbedoTexture, vec2<i32>(i32(x.y), i32(y.y)), 0).x;
  let top = q00 + (q10 - q00) * x.z;
  let bottom = q01 + (q11 - q01) * x.z;
  return clamp(top + (bottom - top) * y.z, 0.0, 1.0);
}
`;
}

interface LutSnapshot {
  readonly width: number;
  readonly height: number;
  readonly values: Float32Array<ArrayBuffer>;
  readonly noVAxis: Float32Array<ArrayBuffer>;
  readonly roughnessAxis: Float32Array<ArrayBuffer>;
  readonly textureBytes: number;
  readonly axisBytes: number;
  readonly totalBytes: number;
}

function errorText(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (error !== null && typeof error === 'object' && 'message' in error &&
      typeof error.message === 'string') return error.message;
  return String(error);
}

function destroyAll(resources: readonly { destroy(): void }[]): unknown[] {
  const errors: unknown[] = [];
  for (const resource of resources) {
    try { resource.destroy(); } catch (error) { errors.push(error); }
  }
  return errors;
}

function snapshotLut(lut: TerraGltfSheenDirectionalAlbedoLut): LutSnapshot {
  if (!lut || typeof lut !== 'object') {
    throw new TerraGltfSheenDirectionalAlbedoGpuError('A sheen directional-albedo LUT is required.');
  }
  const width = lut.noVSampleCount;
  const height = lut.roughnessSampleCount;
  const sourceValues = lut.copyR32FloatData();
  const sourceNoVAxis = lut.copyNoVCoordinates();
  const sourceRoughnessAxis = lut.copyRoughnessCoordinates();
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) ||
      width < TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.minimumAxisSampleCount ||
      height < TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.minimumAxisSampleCount ||
      width > TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.maximumNoVSampleCount ||
      height > TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.maximumRoughnessSampleCount ||
      width * height > TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.maximumSampleCount ||
      !(sourceValues instanceof Float32Array) || sourceValues.length !== width * height ||
      !(sourceNoVAxis instanceof Float32Array) || sourceNoVAxis.length !== width ||
      !(sourceRoughnessAxis instanceof Float32Array) || sourceRoughnessAxis.length !== height) {
    throw new TerraGltfSheenDirectionalAlbedoGpuError('LUT dimensions or typed-array data are inconsistent.');
  }
  const values = new Float32Array(new ArrayBuffer(sourceValues.byteLength));
  const noVAxis = new Float32Array(new ArrayBuffer(sourceNoVAxis.byteLength));
  const roughnessAxis = new Float32Array(new ArrayBuffer(sourceRoughnessAxis.byteLength));
  values.set(sourceValues);
  noVAxis.set(sourceNoVAxis);
  roughnessAxis.set(sourceRoughnessAxis);
  for (const [axisName, axis] of [['NdotV', noVAxis], ['roughness', roughnessAxis]] as const) {
    if (axis[0] !== 0 || axis[axis.length - 1] !== 1) {
      throw new TerraGltfSheenDirectionalAlbedoGpuError(axisName + ' axis must include exact 0 and 1 endpoints.');
    }
    for (let index = 0; index < axis.length; index += 1) {
      const value = axis[index]!;
      if (!Number.isFinite(value) || value < 0 || value > 1 ||
          (index > 0 && !(value > axis[index - 1]!))) {
        throw new TerraGltfSheenDirectionalAlbedoGpuError(axisName + ' axis must be finite, bounded, and strictly increasing.');
      }
    }
  }
  for (const value of values) {
    if (!Number.isFinite(value) || value < 0 || value > 1) {
      throw new TerraGltfSheenDirectionalAlbedoGpuError('LUT data must be finite and in [0, 1].');
    }
  }

  const textureBytes = values.byteLength;
  const axisBytes = noVAxis.byteLength + roughnessAxis.byteLength;
  const totalBytes = textureBytes + axisBytes;
  if (!Number.isSafeInteger(totalBytes) || totalBytes > MAX_TERRA_GLTF_SHEEN_LUT_GPU_BYTES) {
    throw new TerraGltfSheenDirectionalAlbedoGpuError(
      'GPU LUT footprint exceeds ' + MAX_TERRA_GLTF_SHEEN_LUT_GPU_BYTES + ' bytes.',
    );
  }
  return { width, height, values, noVAxis, roughnessAxis, textureBytes, axisBytes, totalBytes };
}

function validateDevice(device: GPUDevice, snapshot: LutSnapshot): void {
  if (!device || typeof device !== 'object' || !device.limits || !device.queue) {
    throw new TerraGltfSheenDirectionalAlbedoGpuError('A valid GPUDevice is required.');
  }
  const limits = device.limits;
  if (snapshot.width > limits.maxTextureDimension2D ||
      snapshot.height > limits.maxTextureDimension2D) {
    throw new TerraGltfSheenDirectionalAlbedoGpuError('LUT dimensions exceed maxTextureDimension2D.');
  }
  if (limits.maxStorageBuffersPerShaderStage < 2 || limits.maxSampledTexturesPerShaderStage < 1) {
    throw new TerraGltfSheenDirectionalAlbedoGpuError('Device limits do not allow two storage axes and one LUT texture.');
  }
  for (const [label, bytes] of [
    ['NdotV axis', snapshot.noVAxis.byteLength],
    ['roughness axis', snapshot.roughnessAxis.byteLength],
  ] as const) {
    if (bytes > limits.maxBufferSize || bytes > limits.maxStorageBufferBindingSize) {
      throw new TerraGltfSheenDirectionalAlbedoGpuError(label + ' exceeds device buffer/binding limits.');
    }
  }
}

async function withSetupScopes<T>(device: GPUDevice, operation: () => T): Promise<T> {
  let validationPushed = false;
  let memoryPushed = false;
  let operationError: unknown;
  let operationFailed = false;
  let value!: T;
  const scopeErrors: unknown[] = [];
  try {
    device.pushErrorScope('validation');
    validationPushed = true;
    device.pushErrorScope('out-of-memory');
    memoryPushed = true;
    value = operation();
  } catch (error) {
    operationFailed = true;
    operationError = error;
  }

  const pending: Promise<GPUError | null>[] = [];
  if (memoryPushed) {
    memoryPushed = false;
    try { pending.push(device.popErrorScope()); } catch (error) { scopeErrors.push(error); }
  }
  if (validationPushed) {
    validationPushed = false;
    try { pending.push(device.popErrorScope()); } catch (error) { scopeErrors.push(error); }
  }
  for (const result of await Promise.allSettled(pending)) {
    if (result.status === 'rejected') scopeErrors.push(result.reason);
    else if (result.value) scopeErrors.push(result.value);
  }

  if (operationFailed || scopeErrors.length > 0) {
    const details = scopeErrors.length > 0
      ? ' GPU error scopes: ' + scopeErrors.map(errorText).join('; ')
      : '';
    throw new TerraGltfSheenDirectionalAlbedoGpuError(
      'Sheen LUT GPU upload failed: ' +
      (operationFailed ? errorText(operationError) : scopeErrors.map(errorText).join('; ')) + details,
      operationFailed ? operationError : scopeErrors[0],
    );
  }
  return value;
}

function makePaddedTextureRows(snapshot: LutSnapshot): { readonly bytes: Uint8Array<ArrayBuffer>; readonly bytesPerRow: number } {
  const bytesPerRow = Math.ceil((snapshot.width * 4) / 256) * 256;
  const bytes = new Uint8Array(new ArrayBuffer(bytesPerRow * snapshot.height));
  const source = new Uint8Array(snapshot.values.buffer, snapshot.values.byteOffset, snapshot.values.byteLength);
  const rowBytes = snapshot.width * 4;
  for (let row = 0; row < snapshot.height; row += 1) {
    bytes.set(source.subarray(row * rowBytes, (row + 1) * rowBytes), row * bytesPerRow);
  }
  return { bytes, bytesPerRow };
}

/**
 * Upload an R32Float sheen LUT and its nonuniform coordinate axes.
 *
 * All three uploads are enqueued in one synchronous queue segment. Subsequent
 * submissions on this device queue observe them in order. The helper performs
 * no submit, readback, or queue-wide wait. Caller must not use returned resources
 * after dispose; device loss automatically disposes owned resources.
 *
 * Source quadrature has localized ultra-grazing aliasing; this upload utility
 * does not provide a visual-quality or global LUT error guarantee.
 */
export async function createTerraGltfSheenDirectionalAlbedoGpuResources(
  device: GPUDevice,
  lut: TerraGltfSheenDirectionalAlbedoLut,
): Promise<TerraGltfSheenDirectionalAlbedoGpuResources> {
  const snapshot = snapshotLut(lut);
  validateDevice(device, snapshot);
  const lossPromise = device.lost;
  let lost = false;
  let disposed = false;
  let cleanupErrors: unknown[] = [];
  const owned: Array<GPUTexture | GPUBuffer> = [];
  const disposeOwned = (): void => {
    if (disposed) return;
    disposed = true;
    cleanupErrors = destroyAll(owned);
  };
  void lossPromise.then(() => {
    lost = true;
    disposeOwned();
  });

  try {
    const padded = makePaddedTextureRows(snapshot);
    const created = await withSetupScopes(device, () => {
      const texture = device.createTexture({
        label: 'Terra glTF sheen directional albedo R32Float',
        size: [snapshot.width, snapshot.height, 1],
        format: 'r32float',
        usage: TEXTURE_BINDING | TEXTURE_COPY_DST,
      });
      owned.push(texture);
      const textureView = texture.createView({ label: 'Terra glTF sheen directional-albedo LUT view' });
      const noVAxisBuffer = device.createBuffer({
        label: 'Terra glTF sheen LUT NdotV axis',
        size: snapshot.noVAxis.byteLength,
        usage: STORAGE | COPY_DST,
      });
      owned.push(noVAxisBuffer);
      const roughnessAxisBuffer = device.createBuffer({
        label: 'Terra glTF sheen LUT roughness axis',
        size: snapshot.roughnessAxis.byteLength,
        usage: STORAGE | COPY_DST,
      });
      owned.push(roughnessAxisBuffer);

      // writeTexture and writeBuffer are queue operations; their call order is
      // preserved before any later queue.submit made by the caller.
      device.queue.writeTexture(
        { texture },
        padded.bytes,
        { bytesPerRow: padded.bytesPerRow, rowsPerImage: snapshot.height },
        { width: snapshot.width, height: snapshot.height, depthOrArrayLayers: 1 },
      );
      device.queue.writeBuffer(noVAxisBuffer, 0, snapshot.noVAxis);
      device.queue.writeBuffer(roughnessAxisBuffer, 0, snapshot.roughnessAxis);
      return { texture, textureView, noVAxisBuffer, roughnessAxisBuffer };
    });

    if (lost) throw new TerraGltfSheenDirectionalAlbedoGpuError('GPU device was lost during sheen LUT upload.');
    return {
      ...created,
      width: snapshot.width,
      height: snapshot.height,
      textureByteLength: snapshot.textureBytes,
      axisByteLength: snapshot.axisBytes,
      totalByteLength: snapshot.totalBytes,
      get disposed(): boolean { return disposed; },
      dispose: disposeOwned,
    };
  } catch (error) {
    disposeOwned();
    const cleanupDetail = cleanupErrors.length > 0
      ? ' Cleanup errors: ' + cleanupErrors.map(errorText).join('; ')
      : '';
    if (error instanceof TerraGltfSheenDirectionalAlbedoGpuError) {
      throw new TerraGltfSheenDirectionalAlbedoGpuError(error.message + cleanupDetail, error.cause ?? error);
    }
    throw new TerraGltfSheenDirectionalAlbedoGpuError(
      errorText(error) + cleanupDetail,
      error,
    );
  }
}

export const TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_GPU_POLICY = Object.freeze({
  maxOwnedBytes: MAX_TERRA_GLTF_SHEEN_LUT_GPU_BYTES,
  textureFormat: 'r32float',
  axisBufferFormat: 'float32',
  axisBuffers: 2,
  queueOrdering: 'texture upload then NdotV and roughness axis uploads; later submits are queue ordered',
  noImplicitSubmit: true,
  noReadback: true,
  grazingCaveat: TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.grazingReferenceCaveat,
});
