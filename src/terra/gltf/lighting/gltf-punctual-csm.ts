/**
 * Standalone bridge contract between imported punctual direct PBR and one CSM map set.
 *
 * Only one selected directional light may receive the cascade visibility. Point and spot
 * contributions stay unshadowed. Callers must build cascades from the exact selected
 * directional emissionDirection in the same scene generation/frame version as the bound
 * punctual-light buffer; stale or mismatched metadata disables shadows (all direct lights
 * remain visible). The renderer binding is explicit: scene group 0 bindings 3/4 are CSM
 * uniforms and selection metadata; receiver depth views/comparison sampler are group 3.
 * This is shader composition and CPU contract only, not viewer integration or GPU proof.
 */
import {
  evaluateGltfPunctualPbrDirectSum,
  type TerraGltfPunctualPbrMaterial,
  type TerraGltfPunctualPbrRgb,
} from './gltf-punctual-pbr.ts';
import type { LightingVec3, PunctualLighting } from '../../lighting/punctual-lighting.ts';
import { packViewerCsmUniforms, type ViewerCsmUniformInput } from '../../viewer/lighting/viewer-csm-shader.ts';
import { composeTerraGltfPunctualPbrViewerShader } from './gltf-punctual-pbr-renderer.ts';
import {
  createCascadedDirectionalShadowPcfBlendWgsl,
  evaluateTerraCascadedVisibilityBlend,
  type TerraCascadedVisibilityBlendInput,
} from '../../lighting/shadows/cascaded-shadow-split-blend.ts';
import type { TerraDirectionalShadowPcfPattern } from '../../lighting/shadows/directional-shadow-filter.ts';

export const TERRA_PUNCTUAL_CSM_SELECTION_UNIFORM_BYTES = 16;
export const TERRA_PUNCTUAL_CSM_SHADOW_UNIFORMS_BYTES = 336;
export const TERRA_PUNCTUAL_CSM_CASCADE_COUNT = 3;
export const TERRA_PUNCTUAL_CSM_DISABLED_LIGHT_INDEX = 0xffff_ffff;

export interface TerraPunctualCsmFrameSource {
  /** Monotonic scene identity supplied by the owning scene/controller. */
  readonly sceneGeneration: number;
  /** Frame version shared by light-buffer upload and CSM maps. */
  readonly frameVersion: number;
  /** Index in the same ordered light list/storage buffer bound to punctual PBR. */
  readonly lightIndex: number;
  /** Exact transformed glTF emission direction used to fit this frame's cascades. */
  readonly emissionDirection: LightingVec3;
}
export interface TerraPunctualCsmSelectionInput {
  readonly lights: readonly PunctualLighting[];
  readonly sceneGeneration: number;
  readonly frameVersion: number;
  readonly receiverBias?: number;
  /** Omit to render all punctual lights without shadows. */
  readonly cascadeSource?: TerraPunctualCsmFrameSource;
}
export interface TerraPunctualCsmSelection {
  readonly enabled: boolean;
  readonly lightIndex: number;
  readonly sceneGeneration: number;
  readonly frameVersion: number;
  readonly receiverBias: number;
  readonly reason?: string;
}
export interface PreparedTerraPunctualCsmSelection {
  readonly selection: TerraPunctualCsmSelection;
  readonly bytes: Uint8Array<ArrayBuffer>;
}

/**
 * Pack the viewer's 3-cascade matrices plus an exact scene/frame key.
 * The key occupies the unused fourth-matrix tail of the existing 336-byte CSM uniform ABI.
 */
export function prepareTerraPunctualCsmShadowUniform(
  input: ViewerCsmUniformInput,
  sceneGeneration: number,
  frameVersion: number,
): Uint8Array<ArrayBuffer> {
  const scene = u32(sceneGeneration, 'sceneGeneration');
  const frame = u32(frameVersion, 'frameVersion');
  if (input.lightViewProjections.length !== TERRA_PUNCTUAL_CSM_CASCADE_COUNT ||
      input.splitFarDepths.length !== TERRA_PUNCTUAL_CSM_CASCADE_COUNT) {
    throw new RangeError('punctual CSM uniforms require exactly three cascades');
  }
  const packed = packViewerCsmUniforms(input);
  const output = new Uint8Array(new ArrayBuffer(TERRA_PUNCTUAL_CSM_SHADOW_UNIFORMS_BYTES));
  output.set(new Uint8Array(packed.buffer, packed.byteOffset, packed.byteLength));
  const view = new DataView(output.buffer);
  view.setUint32(272, scene, true);
  view.setUint32(276, frame, true);
  return output;
}

function u32(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 0 || value > 0xffff_ffff) {
    throw new RangeError(label + ' must be an unsigned 32-bit integer');
  }
  return value;
}
function vectorF32(value: LightingVec3, label: string): [number, number, number] | undefined {
  if (!Array.isArray(value) || value.length !== 3) return undefined;
  const result: [number, number, number] = [Math.fround(value[0]), Math.fround(value[1]), Math.fround(value[2])];
  return result.every(Number.isFinite) ? result : undefined;
}
function sameDirection(a: LightingVec3, b: LightingVec3): boolean {
  const left = vectorF32(a, 'direction');
  const right = vectorF32(b, 'cascade emission direction');
  return left !== undefined && right !== undefined &&
    left[0] === right[0] && left[1] === right[1] && left[2] === right[2];
}

/**
 * Validate directional source identity before enabling the CSM term. Mismatches fail open:
 * they disable shadowing for this frame rather than applying another light's visibility.
 */
export function resolveTerraPunctualCsmSelection(input: TerraPunctualCsmSelectionInput): TerraPunctualCsmSelection {
  if (!Array.isArray(input.lights)) throw new TypeError('lights must be an array');
  const sceneGeneration = u32(input.sceneGeneration, 'sceneGeneration');
  const frameVersion = u32(input.frameVersion, 'frameVersion');
  const bias = Math.fround(input.receiverBias ?? 0.001);
  if (!Number.isFinite(input.receiverBias ?? 0.001) || !Number.isFinite(bias) || bias < 0 || bias > 1) {
    throw new RangeError('receiverBias must be finite Float32 in [0, 1]');
  }
  const disabled = (reason: string): TerraPunctualCsmSelection => Object.freeze({
    enabled: false,
    lightIndex: TERRA_PUNCTUAL_CSM_DISABLED_LIGHT_INDEX,
    sceneGeneration,
    frameVersion,
    receiverBias: bias,
    reason,
  });
  const source = input.cascadeSource;
  if (!source) return disabled('no CSM source selected; punctual lights render unshadowed');
  const sourceScene = u32(source.sceneGeneration, 'cascadeSource.sceneGeneration');
  const sourceFrame = u32(source.frameVersion, 'cascadeSource.frameVersion');
  if (sourceScene !== sceneGeneration || sourceFrame !== frameVersion) {
    return disabled('CSM scene generation/frame version does not match the punctual-light frame');
  }
  if (!Number.isSafeInteger(source.lightIndex) || source.lightIndex < 0 || source.lightIndex >= input.lights.length) {
    return disabled('CSM source light index is outside the bound punctual-light list');
  }
  const light = input.lights[source.lightIndex];
  if (!light || light.type !== 'directional') {
    return disabled('CSM can shadow only one selected directional light; point and spot remain unshadowed');
  }
  if (!sameDirection(light.emissionDirection, source.emissionDirection)) {
    return disabled('CSM emission direction does not exactly match the selected frame directional light');
  }
  return Object.freeze({
    enabled: true,
    lightIndex: source.lightIndex,
    sceneGeneration,
    frameVersion,
    receiverBias: bias,
  });
}

/** Pack [lightIndex-or-UINT32_MAX, sceneGeneration, frameVersion, receiverBias] into 16 bytes. */
export function prepareTerraPunctualCsmSelectionUniform(
  selection: TerraPunctualCsmSelection,
): PreparedTerraPunctualCsmSelection {
  const sceneGeneration = u32(selection.sceneGeneration, 'sceneGeneration');
  const frameVersion = u32(selection.frameVersion, 'frameVersion');
  const receiverBias = Math.fround(selection.receiverBias);
  if (!Number.isFinite(selection.receiverBias) || !Number.isFinite(receiverBias) ||
      receiverBias < 0 || receiverBias > 1) {
    throw new RangeError('receiverBias must be finite Float32 in [0, 1]');
  }
  const lightIndex = selection.enabled
    ? u32(selection.lightIndex, 'lightIndex')
    : TERRA_PUNCTUAL_CSM_DISABLED_LIGHT_INDEX;
  const buffer = new ArrayBuffer(TERRA_PUNCTUAL_CSM_SELECTION_UNIFORM_BYTES);
  const view = new DataView(buffer);
  view.setUint32(0, lightIndex, true);
  view.setUint32(4, sceneGeneration, true);
  view.setUint32(8, frameVersion, true);
  view.setFloat32(12, receiverBias, true);
  const bytes = new Uint8Array(buffer);
  return Object.freeze({ selection, bytes });
}

const selectionDeclarations = String.raw`
struct TerraPunctualCsmSelectionUniforms {
  lightIndex: u32,
  sceneGeneration: u32,
  frameVersion: u32,
  receiverBias: f32,
}
struct TerraPunctualCsmUniforms {
  view: mat4x4<f32>,
  splitFarDepths: vec4<f32>,
  lightViewProjections: array<mat4x4<f32>, 3>,
  frameKey: vec4<u32>,
  padding: array<vec4<f32>, 3>,
}
@group(0) @binding(3) var<uniform> terraPunctualCsm: TerraPunctualCsmUniforms;
@group(0) @binding(4) var<uniform> terraPunctualCsmSelection: TerraPunctualCsmSelectionUniforms;
`;

function csmPunctualFunctions(cascadeCount: number): string {
  const clipValues = Array.from({ length: cascadeCount }, (_, index) =>
    'terraPunctualCsm.lightViewProjections[' + index + '] * worldPosition').join(',\n    ');
  const splits = Array.from({ length: cascadeCount }, (_, index) =>
    'terraPunctualCsm.splitFarDepths.' + ['x','y','z','w'][index]).join(', ');
  return String.raw`
fn terraPunctualCsmVisibility(point: vec3<f32>) -> f32 {
  if (terraPunctualCsmSelection.sceneGeneration != terraPunctualCsm.frameKey.x ||
      terraPunctualCsmSelection.frameVersion != terraPunctualCsm.frameKey.y) {
    return 1.0;
  }
  let worldPosition = vec4<f32>(point, 1.0);
  let clipPositions = array<vec4<f32>, ${cascadeCount}>(${clipValues});
  let splitFarDepths = array<f32, ${cascadeCount}>(${splits});
  let viewDepth = -(terraPunctualCsm.view * worldPosition).z;
  return terraCascadedDirectionalShadowBlended(
    viewDepth, splitFarDepths, clipPositions, terraPunctualCsmSelection.receiverBias);
}
fn terraGltfPunctualPbrDirectSumCsm(
  lightBuffer: ptr<storage, TerraGltfPunctualLightBufferData, read>,
  point: vec3<f32>,
  normal: vec3<f32>,
  viewDirection: vec3<f32>,
  baseColor: vec3<f32>,
  metallic: f32,
  roughness: f32
) -> vec3<f32> {
  var sum = vec3<f32>(0.0);
  let bound = min(min((*lightBuffer).header.x, (*lightBuffer).header.y),
    min(arrayLength(&(*lightBuffer).lights), 256u));
  for (var lightIndex = 0u; lightIndex < bound; lightIndex += 1u) {
    let light = (*lightBuffer).lights[lightIndex];
    let contribution = terraGltfPunctualPbrOneLight(
      light, point, normal, viewDirection, baseColor, metallic, roughness);
    if (terraPunctualCsmSelection.lightIndex == lightIndex && light.mode.x == 0u &&
        terraPunctualCsmSelection.sceneGeneration == terraPunctualCsm.frameKey.x &&
        terraPunctualCsmSelection.frameVersion == terraPunctualCsm.frameKey.y) {
      sum += contribution * terraPunctualCsmVisibility(point);
    } else {
      // Point and spot lights, plus every non-selected directional, stay unshadowed.
      sum += contribution;
    }
  }
  return sum;
}
`;
}

/**
 * Compose the existing imported punctual PBR viewer shader with a CSM receiver stage.
 * The caller must add group0 binding3 (336-byte CSM uniform), binding4 (16-byte selection),
 * and group3 depth views 0..N-1 plus the comparison sampler at N. The shader uses the shared
 * visibility-only split blend helper (box9 PCF and zero overlap by default); set overlapFraction
 * up to 0.5 to opt in. When blending, fit maps with fitCascadedShadowBlendMaps so both receiver
 * projections cover each transition band. CSM matrices must be fitted from the selected light's
 * exact emissionDirection and match the frame key packed by prepareTerraPunctualCsmSelectionUniform.
 * A binding/metadata mismatch is caller error.
 */
export interface TerraPunctualCsmShaderOptions {
  /** Fraction of the smaller adjacent cascade span blended across each hard split. */
  readonly overlapFraction?: number;
  readonly pattern?: TerraDirectionalShadowPcfPattern;
}

/** Evaluate one CSM visibility using the shared hard/overlap CPU oracle. */
export function evaluateTerraPunctualCsmVisibilityBlend(
  input: TerraCascadedVisibilityBlendInput,
): number {
  return evaluateTerraCascadedVisibilityBlend(input);
}

export function composeTerraGltfPunctualPbrCsmShader(
  cascadeCount = TERRA_PUNCTUAL_CSM_CASCADE_COUNT,
  sourceShader?: string,
  options: TerraPunctualCsmShaderOptions = {},
): string {
  if (cascadeCount !== TERRA_PUNCTUAL_CSM_CASCADE_COUNT) {
    throw new RangeError('cascadeCount for punctual CSM shader must be exactly ' + TERRA_PUNCTUAL_CSM_CASCADE_COUNT);
  }
  const overlapFraction = options.overlapFraction ?? 0;
  const pcfPattern = options.pattern ?? 'box9';
  let shader = composeTerraGltfPunctualPbrViewerShader(sourceShader);
  const bindingMarker = '@group(0) @binding(2) var<storage, read> punctualLights: TerraGltfPunctualLightBufferData;';
  if (shader.indexOf(bindingMarker) < 0 || shader.indexOf(bindingMarker, shader.indexOf(bindingMarker) + bindingMarker.length) >= 0) {
    throw new Error('punctual light storage shader seam is missing or ambiguous');
  }
  shader = shader.replace(bindingMarker, bindingMarker + '\n' + selectionDeclarations);
  const directCall = 'terraGltfPunctualPbrDirectSum(\n    &punctualLights, input.worldPosition, normal, viewDirection,\n    baseColorLinear, metallic, roughness,\n  )';
  if (!shader.includes(directCall) || shader.indexOf(directCall) !== shader.lastIndexOf(directCall)) {
    throw new Error('punctual direct-sum shader seam is missing or ambiguous');
  }
  shader = shader.replace(directCall, 'terraGltfPunctualPbrDirectSumCsm(\n    &punctualLights, input.worldPosition, normal, viewDirection,\n    baseColorLinear, metallic, roughness,\n  )');
  const modelMarker = '@group(2) @binding(0) var<uniform> model: ModelUniforms;';
  if (shader.indexOf(modelMarker) < 0 || shader.indexOf(modelMarker, shader.indexOf(modelMarker) + modelMarker.length) >= 0) {
    throw new Error('viewer model uniform shader seam is missing or ambiguous');
  }
  const shadowWgsl = createCascadedDirectionalShadowPcfBlendWgsl(
    cascadeCount,
    pcfPattern,
    overlapFraction,
  ).replaceAll('@group(0)', '@group(3)');
  shader = shader.replace(modelMarker, modelMarker + '\n' + shadowWgsl + '\n' + csmPunctualFunctions(cascadeCount));
  return shader;
}

/**
 * CPU oracle applying caller-computed final CSM visibility (hard or split-blended) to at most
 * one directional light. The callback is never invoked for point/spot or any other directional source.
 */
export function evaluateTerraGltfPunctualPbrCsmDirectSum(
  lights: readonly PunctualLighting[],
  point: LightingVec3,
  normal: LightingVec3,
  viewDirection: LightingVec3,
  material: TerraGltfPunctualPbrMaterial,
  selection: TerraPunctualCsmSelection,
  visibilityForSelectedDirectional: (lightIndex: number, point: LightingVec3) => number,
): TerraGltfPunctualPbrRgb {
  const selected = selection.enabled ? selection.lightIndex : -1;
  if (selection.enabled && (!Number.isSafeInteger(selected) || selected < 0 || selected >= lights.length ||
      lights[selected]?.type !== 'directional')) {
    throw new RangeError('enabled CSM selection must reference a directional light in the bound list');
  }
  const result: [number, number, number] = [0, 0, 0];
  for (let index = 0; index < lights.length; index += 1) {
    const light = lights[index]!;
    const contribution = evaluateGltfPunctualPbrDirectSum([light], point, normal, viewDirection, material);
    let visibility = 1;
    if (selection.enabled && index === selected && light.type === 'directional') {
      visibility = Math.fround(visibilityForSelectedDirectional(index, point));
      if (!Number.isFinite(visibility) || visibility < 0 || visibility > 1) {
        throw new RangeError('selected-light CSM visibility must be finite and in [0, 1]');
      }
    }
    for (let channel = 0; channel < 3; channel += 1) {
      result[channel] = Math.fround(result[channel]! + Math.fround(contribution[channel]! * visibility));
      if (!Number.isFinite(result[channel]!)) throw new RangeError('summed CSM direct radiance exceeds Float32');
    }
  }
  return result;
}

/** Layout entries to append to caller layouts: group0 additions and group3 receiver bindings. */
export function terraPunctualCsmAdditionalBindingEntries(
  cascadeCount = TERRA_PUNCTUAL_CSM_CASCADE_COUNT,
): {
  readonly sceneGroup: readonly GPUBindGroupLayoutEntry[];
  readonly receiverGroup: readonly GPUBindGroupLayoutEntry[];
} {
  if (cascadeCount !== TERRA_PUNCTUAL_CSM_CASCADE_COUNT) {
    throw new RangeError('cascadeCount for punctual CSM layout must be exactly ' + TERRA_PUNCTUAL_CSM_CASCADE_COUNT);
  }
  const sceneGroup: GPUBindGroupLayoutEntry[] = [
    { binding: 3, visibility: 0x2, buffer: { type: 'uniform', minBindingSize: TERRA_PUNCTUAL_CSM_SHADOW_UNIFORMS_BYTES } },
    { binding: 4, visibility: 0x2, buffer: { type: 'uniform', minBindingSize: TERRA_PUNCTUAL_CSM_SELECTION_UNIFORM_BYTES } },
  ];
  const receiverGroup: GPUBindGroupLayoutEntry[] = [];
  for (let index = 0; index < cascadeCount; index += 1) {
    receiverGroup.push({ binding: index, visibility: 0x2, texture: { sampleType: 'depth', viewDimension: '2d' } });
  }
  receiverGroup.push({ binding: cascadeCount, visibility: 0x2, sampler: { type: 'comparison' } });
  return Object.freeze({
    sceneGroup: Object.freeze(sceneGroup),
    receiverGroup: Object.freeze(receiverGroup),
  });
}
