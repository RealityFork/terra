export const TERRA_VIEWER_MATERIAL_ABI_160_ID = 'terra-viewer-material-160-v1' as const;
export const TERRA_VIEWER_MATERIAL_ABI_224_ID = 'terra-viewer-material-224-normal-occlusion-uv0-v1' as const;
export const TERRA_VIEWER_MATERIAL_ABI_160_BYTES = 160;
export const TERRA_VIEWER_MATERIAL_ABI_224_BYTES = 224;

export interface TerraViewerMaterialUniformAbi {
  readonly id: typeof TERRA_VIEWER_MATERIAL_ABI_160_ID | typeof TERRA_VIEWER_MATERIAL_ABI_224_ID;
  readonly byteLength: 160 | 224;
  readonly vec4FieldCount: 10 | 14;
  readonly fields: readonly string[];
}

export class TerraViewerMaterialAbiError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraViewerMaterialAbiError';
  }
}

const BASE_FIELDS = Object.freeze([
  'baseColorFactor',
  'emissiveFactor',
  'factors',
  'alpha',
  'baseColorUvRow0',
  'baseColorUvRow1',
  'metallicRoughnessUvRow0',
  'metallicRoughnessUvRow1',
  'emissiveUvRow0',
  'emissiveUvRow1',
]);
const EXTENSION_FIELDS = Object.freeze([
  'normalUvRow0',
  'normalUvRow1',
  'occlusionUvRow0',
  'occlusionUvRow1',
]);

/**
 * Identify the supported material shader layouts from WGSL source. Supported
 * layouts are vec4-only: 160 bytes for the viewer baseline/PBR UV1 and 224 bytes
 * for the optional normal+occlusion UV0 transform rows.
 */
export function inspectTerraViewerMaterialUniformAbi(shaderSource: string): TerraViewerMaterialUniformAbi {
  const body = shaderSource.match(/struct\s+MaterialUniforms\s*\{([\s\S]*?)\n\}/)?.[1];
  if (!body) throw new TerraViewerMaterialAbiError('shader has no MaterialUniforms struct');
  const fields: string[] = [];
  const fieldPattern = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*vec4<f32>\s*,?\s*$/gm;
  for (const match of body.matchAll(fieldPattern)) fields.push(match[1]!);
  if (fields.length !== 10 && fields.length !== 14) {
    throw new TerraViewerMaterialAbiError(
      'unsupported MaterialUniforms layout: expected 10 or 14 vec4 fields, found ' + fields.length,
    );
  }
  const expectedFields = fields.length === 10
    ? BASE_FIELDS
    : [...BASE_FIELDS, ...EXTENSION_FIELDS];
  if (fields.some((name, index) => name !== expectedFields[index])) {
    throw new TerraViewerMaterialAbiError(
      'unsupported MaterialUniforms field order; expected ' + expectedFields.join(', '),
    );
  }
  if (fields.length === 10) {
    if (EXTENSION_FIELDS.some((name) => fields.includes(name))) {
      throw new TerraViewerMaterialAbiError('160-byte material ABI must not contain normal/occlusion UV rows');
    }
    return Object.freeze({
      id: TERRA_VIEWER_MATERIAL_ABI_160_ID,
      byteLength: TERRA_VIEWER_MATERIAL_ABI_160_BYTES,
      vec4FieldCount: 10,
      fields: Object.freeze(fields),
    });
  }
  for (const name of EXTENSION_FIELDS) {
    if (!fields.includes(name)) {
      throw new TerraViewerMaterialAbiError('224-byte material ABI is missing required field "' + name + '"');
    }
  }
  return Object.freeze({
    id: TERRA_VIEWER_MATERIAL_ABI_224_ID,
    byteLength: TERRA_VIEWER_MATERIAL_ABI_224_BYTES,
    vec4FieldCount: 14,
    fields: Object.freeze(fields),
  });
}

/** Fail closed when a pipeline's expected material contract does not match shader source. */
export function assertTerraViewerMaterialUniformAbi(
  shaderSource: string,
  expected: TerraViewerMaterialUniformAbi['id'] | 160 | 224,
): TerraViewerMaterialUniformAbi {
  const abi = inspectTerraViewerMaterialUniformAbi(shaderSource);
  const matches = typeof expected === 'number'
    ? abi.byteLength === expected
    : abi.id === expected;
  if (!matches) {
    throw new TerraViewerMaterialAbiError(
      'material shader ABI is ' + abi.id + ' (' + abi.byteLength +
      ' bytes), but caller expected ' + expected,
    );
  }
  return abi;
}

/** Verify that the host-side material payload exactly matches a shader ABI. */
export function assertTerraViewerMaterialUniformPayload(
  shaderSource: string,
  payload: ArrayBufferView,
): TerraViewerMaterialUniformAbi {
  const abi = inspectTerraViewerMaterialUniformAbi(shaderSource);
  if (payload.byteLength !== abi.byteLength) {
    throw new TerraViewerMaterialAbiError(
      'material payload has ' + payload.byteLength + ' bytes; shader ABI requires ' + abi.byteLength,
    );
  }
  return abi;
}

/** Build the exact material bind-group-layout entry for this shader ABI. */
export function createTerraViewerMaterialUniformLayoutEntry(
  shaderSource: string,
  visibility: GPUShaderStageFlags,
): GPUBindGroupLayoutEntry {
  const abi = inspectTerraViewerMaterialUniformAbi(shaderSource);
  return {
    binding: 0,
    visibility,
    buffer: { type: 'uniform', minBindingSize: abi.byteLength },
  };
}

/**
 * Validate an existing material layout entry before composing it with a shader.
 * Exact minBindingSize prevents reusing the 160-byte viewer/punctual layout for
 * the 224-byte normal/occlusion shader (and rejects unrecognized larger ABIs).
 */
export function assertTerraViewerMaterialUniformLayoutEntry(
  shaderSource: string,
  entry: GPUBindGroupLayoutEntry,
): TerraViewerMaterialUniformAbi {
  const abi = inspectTerraViewerMaterialUniformAbi(shaderSource);
  if (entry.binding !== 0 || entry.buffer?.type !== 'uniform' ||
      entry.buffer.minBindingSize !== abi.byteLength) {
    throw new TerraViewerMaterialAbiError(
      'material bind-group layout entry must use binding 0 uniform with minBindingSize ' + abi.byteLength,
    );
  }
  return abi;
}

/**
 * Create a safe binding entry for an already-created uniform buffer. A 160-byte
 * viewer buffer cannot be bound to the 224-byte opt-in shader. The returned
 * explicit range prevents an oversized buffer from silently changing the ABI.
 */
export function createTerraViewerMaterialUniformBindingEntry(
  shaderSource: string,
  buffer: GPUBuffer,
): GPUBindGroupEntry {
  const abi = inspectTerraViewerMaterialUniformAbi(shaderSource);
  if (!Number.isSafeInteger(buffer.size) || buffer.size < abi.byteLength) {
    throw new TerraViewerMaterialAbiError(
      'material uniform buffer has ' + buffer.size + ' bytes; shader ABI requires at least ' + abi.byteLength,
    );
  }
  return {
    binding: 0,
    resource: { buffer, offset: 0, size: abi.byteLength },
  };
}
