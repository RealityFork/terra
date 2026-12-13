import {
  prepareViewerPatchGiScene,
  VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS,
  type ViewerPatchGiDirectLight,
} from '../../viewer/viewer-patch-gi-scene-adapter.ts';
import { validateTerraDirectionalPatchLight } from './patch-directional-light.ts';
import { snapshotTerraPatchGiSpotLight, type TerraPatchGiSpotLight } from './patch-gi-punctual-source.ts';
import { PUNCTUAL_LIGHTING_WGSL } from '../../lighting/punctual-lighting.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { TerraPatchGiSurfaceSample } from './patch-diffuse-gi-interpolation.ts';
import type {
  TerraPatchGiGlbGpuFrame,
  TerraPatchGiGlbGpuFrameCoordinator,
} from './patch-gi-glb-gpu-frame-coordinator.ts';
import {
  createTerraPatchGiPbrRasterShader,
  createTerraPatchGiPbrRasterSdrShader,
  prepareTerraPatchGiPbrRasterScene,
  type TerraPatchGiPbrRasterScene,
} from './patch-gi-pbr-raster.ts';

export const TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHTS = VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS;
export const TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_HEADER_BYTES = 16;
export const TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_RECORD_BYTES = 48;
export const TERRA_PATCH_GI_PBR_BRIDGE_SPOT_RECORD_BYTES = 64;
export const TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES = 400;
export const TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_PACKET_ABI_VERSION = 2;
const MAX_FRAME_DIRECT_LIGHTS = 16;
export const MAX_FRAME_DIRECT_LIGHT_BYTES = TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_HEADER_BYTES +
  MAX_FRAME_DIRECT_LIGHTS * TERRA_PATCH_GI_PBR_BRIDGE_SPOT_RECORD_BYTES;

export interface TerraPatchGiPbrLightPacket {
  readonly count: number;
  readonly abiVersion: 2;
  /** Header vec4 then variable-stride records: 48B for point/directional, 64B for spot. */
  readonly data: Float32Array;
  readonly byteLength: number;
}

export interface TerraPatchGiPbrBridgeFrame {
  readonly rasterScene: TerraPatchGiPbrRasterScene;
  readonly giFrame: TerraPatchGiGlbGpuFrame;
  /** Packed from giFrame.directLights, the exact immutable list used by GI solve. */
  readonly directLights: TerraPatchGiPbrLightPacket;
}

export interface TerraPatchGiPbrBridgeFrameOptions {
  readonly directLight?: ViewerPatchGiDirectLight;
  readonly directLights?: readonly ViewerPatchGiDirectLight[];
  readonly seed?: number;
  /** For each raster patch, the matching entry in the caller's surfaceSamples array. */
  readonly surfaceSampleIndexByPatch?: readonly number[];
}

export class TerraPatchGiPbrBridgeError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraPatchGiPbrBridgeError';
  }
}

export interface TerraPatchGiPbrBridgeDeviceLimits {
  readonly maxBindGroups: number;
  readonly maxStorageBuffersPerShaderStage: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxBufferSize: number;
}

export function validateTerraPatchGiPbrBridgeLimits(
  limits: TerraPatchGiPbrBridgeDeviceLimits,
  patchCount: number,
  lightCount: number,
  /** Exact packed packet length; omitted means worst-case spot records for all lights. */
  encodedLightBytes = TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_HEADER_BYTES +
    lightCount * TERRA_PATCH_GI_PBR_BRIDGE_SPOT_RECORD_BYTES,
): { readonly surfaceBytes: number; readonly lightBytes: number } {
  if (!Number.isSafeInteger(patchCount) || patchCount < 1 || patchCount > 128) {
    throw new TerraPatchGiPbrBridgeError('patchCount must be in [1, 128]');
  }
  if (!Number.isSafeInteger(lightCount) || lightCount < 0 || lightCount > TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHTS) {
    throw new TerraPatchGiPbrBridgeError('lightCount must be in [0, 8]');
  }
  if (!limits || limits.maxBindGroups < 4 || limits.maxStorageBuffersPerShaderStage < 2) {
    throw new TerraPatchGiPbrBridgeError('device must support four bind groups and two fragment storage buffers');
  }
  const surfaceBytes = patchCount * 16;
  const lightBytes = encodedLightBytes;
  if (!Number.isSafeInteger(lightBytes) || lightBytes < TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_HEADER_BYTES ||
      lightBytes > TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES) {
    throw new TerraPatchGiPbrBridgeError('encoded direct-light packet must fit the 400-byte ABI cap');
  }
  if (Math.max(surfaceBytes, lightBytes) > limits.maxStorageBufferBindingSize ||
      Math.max(surfaceBytes, lightBytes) > limits.maxBufferSize) {
    throw new TerraPatchGiPbrBridgeError('PBR GI bridge storage buffers exceed device buffer limits');
  }
  return Object.freeze({ surfaceBytes, lightBytes });
}

function readVec3(value: unknown, label: string, minimum: number, maximum: number): [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraPatchGiPbrBridgeError(label + ' must be a three-number tuple');
  }
  const result: [number, number, number] = [0, 0, 0];
  for (let axis = 0; axis < 3; axis += 1) {
    const component: unknown = value[axis];
    if (typeof component !== 'number' || !Number.isFinite(component) ||
        component < minimum || component > maximum || !Number.isFinite(Math.fround(component))) {
      throw new TerraPatchGiPbrBridgeError(label + ' is outside its finite Float32 range');
    }
    result[axis] = Math.fround(component);
  }
  return result;
}

function snapshotBridgeLight(input: ViewerPatchGiDirectLight, allowPointRange: boolean): ViewerPatchGiDirectLight {
  if (!input || typeof input !== 'object') {
    throw new TerraPatchGiPbrBridgeError('direct source must be a point or directional light record');
  }
  if (input.kind === 'point') {
    const position = readVec3(input.light?.position, 'point light position', -1e4, 1e4);
    const intensity = readVec3(input.light?.intensity, 'point light intensity', 0, 1e4);
    const range = input.light?.range;
    if (range !== undefined && !allowPointRange) throw new TerraPatchGiPbrBridgeError('Patch GI does not support point light range');
    if (range !== undefined && (!Number.isFinite(range) || range <= 0 || range > 1e4 || Math.fround(range) <= Math.fround(1e-4))) {
      throw new TerraPatchGiPbrBridgeError('point light range must be finite and in (0.0001, 10000] after Float32 rounding');
    }
    return Object.freeze({
      kind: 'point' as const,
      light: Object.freeze({
        position: Object.freeze(position) as readonly [number, number, number],
        intensity: Object.freeze(intensity) as readonly [number, number, number],
        ...(range === undefined ? {} : { range: Math.fround(range) }),
      }),
    });
  }
  if (input.kind === 'directional') {
    let normalized: ReturnType<typeof validateTerraDirectionalPatchLight>;
    try {
      normalized = validateTerraDirectionalPatchLight(input.light);
    } catch (error) {
      throw new TerraPatchGiPbrBridgeError('directional source is invalid: ' +
        (error instanceof Error ? error.message : String(error)), { cause: error });
    }
    return Object.freeze({
      kind: 'directional' as const,
      light: Object.freeze({
        directionToLight: Object.freeze([...normalized.directionToLight]) as readonly [number, number, number],
        irradiance: Object.freeze([...normalized.irradiance]) as readonly [number, number, number],
      }),
    });
  }
  if (input.kind === 'spot') {
    try {
      return Object.freeze({ kind: 'spot' as const, light: snapshotTerraPatchGiSpotLight(input.light) });
    } catch (error) {
      throw new TerraPatchGiPbrBridgeError(
        'spot source is invalid: ' + (error instanceof Error ? error.message : String(error)),
        { cause: error },
      );
    }
  }
  throw new TerraPatchGiPbrBridgeError('direct source kind must be point, directional, or spot');
}

export function snapshotTerraPatchGiPbrBridgeLightOptions(options: TerraPatchGiPbrBridgeFrameOptions, allowPointRange = true) {
  return snapshotLightOptions(options, allowPointRange, TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHTS);
}

function snapshotLightOptions(options: TerraPatchGiPbrBridgeFrameOptions, allowPointRange: boolean, maxCount: number): {
  readonly directLight?: ViewerPatchGiDirectLight;
  readonly directLights?: readonly ViewerPatchGiDirectLight[];
  readonly seed?: number;
} {
  if (options.directLight !== undefined && options.directLights !== undefined) {
    throw new TerraPatchGiPbrBridgeError('provide directLight or directLights, not both');
  }
  const snapshot: {
    directLight?: ViewerPatchGiDirectLight;
    directLights?: readonly ViewerPatchGiDirectLight[];
    seed?: number;
  } = {};
  if (options.directLight !== undefined) snapshot.directLight = snapshotBridgeLight(options.directLight, allowPointRange);
  if (options.directLights !== undefined) {
    if (!Array.isArray(options.directLights) || options.directLights.length > maxCount) {
      throw new TerraPatchGiPbrBridgeError('directLights count must be in [0, ' + maxCount + ']');
    }
    const copied: ViewerPatchGiDirectLight[] = [];
    for (let index = 0; index < options.directLights.length; index += 1) {
      if (!Object.prototype.hasOwnProperty.call(options.directLights, index)) {
        throw new TerraPatchGiPbrBridgeError('directLights must be dense');
      }
      copied.push(snapshotBridgeLight(options.directLights[index]!, allowPointRange));
    }
    snapshot.directLights = Object.freeze(copied);
  }
  if (options.seed !== undefined) snapshot.seed = options.seed;
  return snapshot;
}

/**
 * Pack the coordinator's canonical source list for the PBR direct shader.
 *
 * Point intensity uses inverse-square world units, matching the CPU/GPU patch
 * source model. Directional irradiance is linear RGB irradiance. The shader
 * evaluates Cook-Torrance direct PBR for these same sources; GI remains a
 * separate diffuse one-bounce result and is added once without reapplying
 * albedo.
 */
export function packTerraPatchGiPbrDirectLights(
  lights: readonly ViewerPatchGiDirectLight[],
): TerraPatchGiPbrLightPacket {
  return packDirectLights(lights, TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHTS, TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES);
}

/** Raster frames can use the full direct-light storage binding independently of the GI solve. */
export function packTerraFrameDirectLights(lights: readonly ViewerPatchGiDirectLight[], bindingBytes: number): TerraPatchGiPbrLightPacket {
  const snapshot = snapshotLightOptions({ directLights: lights }, true, MAX_FRAME_DIRECT_LIGHTS);
  return packDirectLights(snapshot.directLights!, MAX_FRAME_DIRECT_LIGHTS, Math.min(bindingBytes, MAX_FRAME_DIRECT_LIGHT_BYTES));
}

/** Fallback lighting keeps the ordered prefix that fits the raster binding. */
export function packTerraFrameDirectLightPrefix(lights: readonly ViewerPatchGiDirectLight[], bindingBytes: number): TerraPatchGiPbrLightPacket {
  let bytes = TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_HEADER_BYTES, count = 0;
  for (const light of lights) {
    bytes += light.kind === 'spot' ? TERRA_PATCH_GI_PBR_BRIDGE_SPOT_RECORD_BYTES : TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_RECORD_BYTES;
    if (count === MAX_FRAME_DIRECT_LIGHTS || bytes > bindingBytes) break;
    count++;
  }
  return packTerraFrameDirectLights(lights.slice(0, count), bindingBytes);
}

function packDirectLights(lights: readonly ViewerPatchGiDirectLight[], maxCount: number, maxBytes: number): TerraPatchGiPbrLightPacket {
  if (!Array.isArray(lights) || lights.length > maxCount) {
    throw new TerraPatchGiPbrBridgeError('direct light count exceeds the supported cap of ' + maxCount);
  }
  let byteLength = TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_HEADER_BYTES;
  for (let index = 0; index < lights.length; index += 1) {
    if (!Object.prototype.hasOwnProperty.call(lights, index)) {
      throw new TerraPatchGiPbrBridgeError('direct light list must be dense');
    }
    const source = lights[index]!;
    if (!source || typeof source !== 'object') {
      throw new TerraPatchGiPbrBridgeError('direct light list must be dense point/directional/spot records');
    }
    byteLength += source.kind === 'spot'
      ? TERRA_PATCH_GI_PBR_BRIDGE_SPOT_RECORD_BYTES
      : TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_RECORD_BYTES;
  }
  if (byteLength > maxBytes) {
    throw new TerraPatchGiPbrBridgeError('serialized light packet exceeds ' + maxBytes + ' bytes');
  }
  const data = new Float32Array(byteLength / 4);
  data.set([
    lights.length,
    TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_PACKET_ABI_VERSION,
    byteLength,
    0,
  ], 0);
  let offset = 4;
  for (const source of lights) {
    if (source.kind === 'point') {
      const position = readVec3(source.light?.position, 'point light position', -1e4, 1e4);
      const intensity = readVec3(source.light?.intensity, 'point light intensity', 0, 1e4);
      const range = source.light.range;
      if (range !== undefined && (!Number.isFinite(range) || range <= 0 || range > 1e4 || Math.fround(range) <= Math.fround(1e-4))) {
        throw new TerraPatchGiPbrBridgeError('point light range must be finite and in (0.0001, 10000] after Float32 rounding');
      }
      data.set([0, 3, range === undefined ? 0 : Math.fround(range), 0], offset);
      data.set(position, offset + 4);
      data.set(intensity, offset + 8);
      offset += 12;
    } else if (source.kind === 'directional') {
      const direction = readVec3(source.light?.directionToLight, 'directional direction', -1, 1);
      const irradiance = readVec3(source.light?.irradiance, 'directional irradiance', 0, 1e4);
      const length = Math.hypot(...direction);
      if (!Number.isFinite(length) || Math.abs(length - 1) > 2e-5) {
        throw new TerraPatchGiPbrBridgeError('directional direction must be normalized');
      }
      data.set([1, 3, 0, 0], offset);
      data.set(direction, offset + 4);
      data.set(irradiance, offset + 8);
      offset += 12;
    } else if (source.kind === 'spot') {
      let light: TerraPatchGiSpotLight;
      try {
        light = snapshotTerraPatchGiSpotLight(source.light);
      } catch (error) {
        throw new TerraPatchGiPbrBridgeError(
          'spot source is invalid: ' + (error instanceof Error ? error.message : String(error)),
          { cause: error },
        );
      }
      data.set([2, 4, light.range ?? 0, light.innerConeAngle], offset);
      data.set([...light.position, light.outerConeAngle], offset + 4);
      data.set([...light.emissionDirection, 0], offset + 8);
      const incidentColor = light.color.map((component) => Math.fround(component * light.intensity));
      if (!incidentColor.every((component) => Number.isFinite(component))) {
        throw new TerraPatchGiPbrBridgeError('spot color times intensity exceeds finite Float32 range');
      }
      data.set([...incidentColor, 0], offset + 12);
      offset += 16;
    } else {
      throw new TerraPatchGiPbrBridgeError('direct light kind must be point, directional, or spot');
    }
  }
  return Object.freeze({
    count: lights.length,
    abiVersion: TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_PACKET_ABI_VERSION,
    data,
    byteLength: data.byteLength,
  });
}

/**
 * Standalone WGSL variant that evaluates the coordinator snapshot as direct
 * PBR and consumes the one-bounce GPU surface result. Group 3 binding 0 is
 * indirect radiance; binding 1 is this packed bounded direct-light list.
 */
export function createTerraPatchGiPbrMultiLightSdrShader(): string {
  return composeTerraPbrMultiLightShader(createTerraPatchGiPbrRasterSdrShader(), 1);
}

/** Linear HDR variant; the caller performs output tone mapping and encoding. */
export function createTerraPatchGiPbrMultiLightLinearShader(): string {
  return composeTerraPbrMultiLightShader(createTerraPatchGiPbrRasterShader(), 1);
}

/** Add the same bounded direct-light evaluator to a compatible production PBR shader. */
export function composeTerraPbrMultiLightShader(
  source: string,
  binding: 0 | 1 | 2,
  variant: 'baseline' | 'ior-clearcoat' | 'ior-specular' | 'ior-specular-clearcoat' | 'ior-clearcoat-textured' |
    'ior-specular-textured' | 'sheen' | 'layered' | 'anisotropy' | 'iridescence' = 'baseline',
): string {
  let shader = source;
  const vertexMarker = 'struct VertexInput {';
  if (!shader.includes(vertexMarker)) {
    throw new TerraPatchGiPbrBridgeError('PBR shader vertex seam is missing');
  }
  shader = shader.replace(vertexMarker,
    '@group(3) @binding(' + binding + ') var<storage, read> terraPatchGiLights: array<vec4<f32>>;\n' + vertexMarker);
  let lightEvaluator = `fn terraPatchGiPbrDirect(
  baseColor: vec3<f32>,
  metallic: f32,
  roughness: f32,
  normal: vec3<f32>,
  viewDirection: vec3<f32>,
  worldPosition: vec3<f32>,
) -> vec3<f32> {
  let countValue = terraPatchGiLights[0].x;
  let versionValue = terraPatchGiLights[0].y;
  let byteLengthValue = terraPatchGiLights[0].z;
  let vec4Count = arrayLength(&terraPatchGiLights);
  if (countValue < 0.0 || countValue > ${MAX_FRAME_DIRECT_LIGHTS}.0 || fract(countValue) != 0.0 ||
      versionValue != 2.0 || byteLengthValue < 16.0 || byteLengthValue > f32(vec4Count) * 16.0 ||
      fract(byteLengthValue) != 0.0 || vec4Count < 1u) {
    return vec3<f32>(0.0);
  }
  let count = u32(countValue);
  var offset = 1u;
  var total = vec3<f32>(0.0);
  for (var index = 0u; index < count; index += 1u) {
    if (offset >= vec4Count) { return vec3<f32>(0.0); }
    let lightRecord = terraPatchGiLights[offset];
    let kindValue = lightRecord.x;
    let strideValue = lightRecord.y;
    if (kindValue < 0.0 || kindValue > 2.0 || fract(kindValue) != 0.0) {
      return vec3<f32>(0.0);
    }
    let kind = u32(kindValue);
    let expectedStride = select(3u, 4u, kind == 2u);
    if (strideValue != f32(expectedStride) || offset + expectedStride > vec4Count) {
      return vec3<f32>(0.0);
    }
    if (kind == 0u) {
      let position = terraPatchGiLights[offset + 1u].xyz;
      let radiance = terraPatchGiLights[offset + 2u].rgb;
      let toLight = position - worldPosition;
      let distanceSquared = dot(toLight, toLight);
      // Preserve the legacy unbounded branch; ranged point lights use the glTF range envelope.
      if (distanceSquared >= 1.0e-8) {
        let distance = sqrt(distanceSquared);
        if (lightRecord.z > 0.0) {
          let ratio = distance / lightRecord.z;
          let rangeBase = max(1.0 - ratio * ratio * ratio * ratio, 0.0);
          let pbrAttenuation = rangeBase * rangeBase / max(distanceSquared, 1.0e-4);
          let desiredAttenuation = punctualRangeAttenuation(distance, lightRecord.z);
          if (pbrAttenuation > 0.0 && desiredAttenuation > 0.0) {
            total += terraPbrDirectLighting(
              baseColor, metallic, roughness, normal, viewDirection, toLight,
              radiance * (desiredAttenuation / pbrAttenuation), distance, lightRecord.z);
          }
        } else {
          let range = max(distance * 1024.0, 1.0);
          let denominatorCorrection = max(distanceSquared, 1.0e-4) / distanceSquared;
          total += terraPbrDirectLighting(
            baseColor, metallic, roughness, normal, viewDirection, toLight,
            radiance * denominatorCorrection, distance, range);
        }
      }
    } else if (kind == 1u) {
      let direction = terraPatchGiLights[offset + 1u].xyz;
      let irradiance = terraPatchGiLights[offset + 2u].rgb;
      total += terraPbrDirectLighting(
        baseColor, metallic, roughness, normal, viewDirection, direction,
        irradiance, 1.0, 1024.0);
    } else {
      let positionAndOuter = terraPatchGiLights[offset + 1u];
      let emission = terraPatchGiLights[offset + 2u].xyz;
      let colorIntensity = terraPatchGiLights[offset + 3u].rgb;
      let toLight = positionAndOuter.xyz - worldPosition;
      let distanceSquared = dot(toLight, toLight);
      if (distanceSquared >= 1.0e-8) {
        let distance = sqrt(distanceSquared);
        let punctual = punctualIncidentFactor(
          2u, worldPosition, positionAndOuter.xyz, emission, lightRecord.z, lightRecord.w, positionAndOuter.w);
        let pbrRange = select(max(distance * 1024.0, 1.0), lightRecord.z, lightRecord.z > 0.0);
        let ratio = distance / pbrRange;
        let rangeBase = max(1.0 - ratio * ratio * ratio * ratio, 0.0);
        let pbrAttenuation = rangeBase * rangeBase / max(distanceSquared, 1.0e-4);
        if (punctual.w > 0.0 && pbrAttenuation > 0.0) {
          total += terraPbrDirectLighting(
            baseColor, metallic, roughness, normal, viewDirection, toLight,
            colorIntensity * (punctual.w / pbrAttenuation), distance, pbrRange);
        }
      }
    }
    offset += expectedStride;
  }
  if (f32(offset * 16u) != byteLengthValue) { return vec3<f32>(0.0); }
  return total;
}

`;
  const isTexturedCoat = variant === 'ior-clearcoat-textured';
  const isTexturedSpecular = variant === 'ior-specular-textured';
  const isCoated = variant === 'ior-clearcoat' || variant === 'ior-specular-clearcoat' || isTexturedCoat;
  const isSpecular = variant === 'ior-specular' || variant === 'ior-specular-clearcoat' || isTexturedSpecular;
  const sampleParameter = isTexturedCoat ? '  coatSamples: vec2<f32>,\n' :
    isTexturedSpecular ? '  specularFresnel: vec4<f32>,\n' : '';
  const sampleArgument = isTexturedCoat ? 'coatSamples, ' : isTexturedSpecular ? 'specularFresnel, ' : '';
  const coatFactorSample = isTexturedCoat ? 'coatSamples.x' : '1.0';
  const coatRoughnessSample = isTexturedCoat ? 'coatSamples.y' : '1.0';
  const sampledLightVariants: Partial<Record<typeof variant, {
    readonly parameters: string;
    readonly arguments: string;
    readonly fragmentArguments: string;
    readonly functionName: string;
  }>> = {
    layered: {
      parameters: 'surface: TerraStaticLayeredSurface', arguments: 'surface',
      fragmentArguments: 'layeredSurface', functionName: 'terraStaticLayeredLight',
    },
    anisotropy: {
      parameters: 'frame: TerraStaticAnisotropyFrame', arguments: 'frame',
      fragmentArguments: 'anisotropyFrame', functionName: 'terraStaticAnisotropyLight',
    },
    sheen: {
      parameters: 'sheen: vec4<f32>,\n  sheenViewAlbedo: f32', arguments: 'sheen, sheenViewAlbedo',
      fragmentArguments: 'sheen, sheenViewAlbedo', functionName: 'terraStaticSheenLight',
    },
    iridescence: {
      parameters: 'film: vec3<f32>', arguments: 'film',
      fragmentArguments: 'iridescenceFilm', functionName: 'terraStaticIridescenceLight',
    },
  };
  if (variant === 'baseline') {
    // Match the complete fixed-size header before parsing variable-length light records.
    const size = '  let vec4Count = arrayLength(&terraPatchGiLights);';
    lightEvaluator = lightEvaluator.replace(size, `${size}
  if (vec4Count >= 4u && all(terraPatchGiLights[0].xyz == vec3f(1.0, ${TERRA_PATCH_GI_PBR_BRIDGE_LIGHT_PACKET_ABI_VERSION}.0, 64.0)) &&
      all(terraPatchGiLights[1].xy == vec2f(1.0, 3.0))) {
    return terraPbrDirectLighting(baseColor, metallic, roughness, normal, viewDirection,
      terraPatchGiLights[2].xyz, terraPatchGiLights[3].rgb, 1.0, 1024.0);
  }`);
  }
  const sampledLight = sampledLightVariants[variant];
  let materialHelper = '';
  if (sampledLight) {
    lightEvaluator = lightEvaluator
      .replace(
        '  normal: vec3<f32>,\n  viewDirection: vec3<f32>,',
        '  normal: vec3<f32>,\n  ' + sampledLight.parameters + ',\n  viewDirection: vec3<f32>,',
      )
      .replaceAll('terraPbrDirectLighting(', sampledLight.functionName + '(')
      .replaceAll('roughness, normal, viewDirection,', 'roughness, normal, ' + sampledLight.arguments + ', viewDirection,');
  } else if (variant !== 'baseline') {
    if (lightEvaluator.split('  normal: vec3<f32>,\n  viewDirection: vec3<f32>,').length !== 2 ||
        lightEvaluator.split('roughness, normal, viewDirection,').length !== 5 ||
        lightEvaluator.split('terraPbrDirectLighting(').length !== 5) {
      throw new TerraPatchGiPbrBridgeError('bounded material light evaluator seams changed');
    }
    lightEvaluator = lightEvaluator
      .replace(
        '  normal: vec3<f32>,\n  viewDirection: vec3<f32>,',
        '  normal: vec3<f32>,\n  coatNormal: vec3<f32>,\n' + sampleParameter + '  viewDirection: vec3<f32>,',
      )
      .replaceAll('terraPbrDirectLighting(', 'terraStaticMaterialLight(')
      .replaceAll('roughness, normal, viewDirection,', 'roughness, normal, coatNormal, ' + sampleArgument + 'viewDirection,');
    const directFunction = isSpecular ? 'terraGltfIorSpecularDirectLighting' : 'terraPbrDirectLighting';
    const extra = isTexturedSpecular ? 'specularFresnel.rgb, specularFresnel.w, ' :
      isSpecular ? 'material.iorSpecular.rgb, material.iorSpecular.w, ' : 'material.iorF0.x, ';
    const finish = isCoated ? `
  let ratio = distance / range;
  let fadeBase = max(1.0 - ratio * ratio * ratio * ratio, 0.0);
  let incident = max(radiance, vec3<f32>(0.0)) * fadeBase * fadeBase /
    max(distance * distance, 1.0e-4);
  return terraGltfClearcoatDirect(
    base, vec3<f32>(0.0), incident, material.clearcoatFactors.x, ${coatFactorSample},
    material.clearcoatFactors.y, ${coatRoughnessSample}, coatNormal, viewDirection, lightDirection);
` : '\n  return base;\n';
    materialHelper = `fn terraStaticMaterialLight(
  baseColor: vec3<f32>, metallic: f32, roughness: f32,
  normal: vec3<f32>, coatNormal: vec3<f32>,
${sampleParameter}  viewDirection: vec3<f32>,
  lightDirection: vec3<f32>, radiance: vec3<f32>, distance: f32, range: f32,
) -> vec3<f32> {
  let base = ${directFunction}(baseColor, metallic, roughness, ${extra}normal,
    viewDirection, lightDirection, radiance, distance, range);${finish}
}

`;
  }
  if (!shader.includes(vertexMarker)) {
    throw new TerraPatchGiPbrBridgeError('PBR shader vertex seam is missing');
  }
  shader = shader.replace(vertexMarker, PUNCTUAL_LIGHTING_WGSL + '\n' + materialHelper + lightEvaluator + vertexMarker);
  const oldDirect = `  let direct = terraPbrDirectLighting(
    baseColorLinear,
    metallic,
    roughness,
    normal,
    viewDirection,
    toLight,
    scene.lightRadiance.rgb,
    distanceToLight,
    scene.lightPositionRange.w
  );`;
  const newDirect = `  let direct = terraPatchGiPbrDirect(
    baseColorLinear, metallic, roughness, normal, viewDirection, input.worldPosition); `;
  if (variant === 'baseline') {
    if (!shader.includes(oldDirect)) throw new TerraPatchGiPbrBridgeError('PBR single-light call seam is missing');
    shader = shader.replace(oldDirect, newDirect.trimEnd());
  } else {
    const directStart = shader.indexOf('  let direct = ');
    const directEnd = shader.indexOf('\n  );', directStart);
    if (directStart < 0 || directEnd < 0 || shader.indexOf('  let direct = ', directStart + 1) >= 0) {
      throw new TerraPatchGiPbrBridgeError('extension direct-light call seam is missing or ambiguous');
    }
    const sampledMaterialArguments = isTexturedCoat ? ', clearcoatTextureSamples' :
      isTexturedSpecular ? ', vec4<f32>(dielectricF0, specularStrength)' : '';
    const materialArguments = sampledLight?.fragmentArguments ??
      ((isCoated ? 'clearcoatNormal' : 'normal') + sampledMaterialArguments);
    const call = '  let direct = terraPatchGiPbrDirect(\n' +
      '    baseColorLinear, metallic, roughness, normal, ' + materialArguments + ', viewDirection, input.worldPosition);';
    shader = shader.slice(0, directStart) + call + shader.slice(directEnd + '\n  );'.length);
    if (isCoated) {
      const coatStart = shader.indexOf('  let clearcoatDistanceRatio = ');
      const finalMarker = '  let linearColor = clamp(layeredRadiance, vec3<f32>(0.0), vec3<f32>(65504.0));';
      const coatEnd = shader.indexOf(finalMarker, coatStart);
      if (coatStart < 0 || coatEnd < 0) throw new TerraPatchGiPbrBridgeError('clearcoat layering seam is missing');
      const emissionFactorSample = isTexturedCoat ? 'clearcoatTextureSamples.x' : '1.0';
      const emissionRoughnessSample = isTexturedCoat ? 'clearcoatTextureSamples.y' : '1.0';
      const emission = `  let layeredEmission = terraGltfClearcoatDirect(
    vec3<f32>(0.0), emissiveLinear, vec3<f32>(0.0), material.clearcoatFactors.x, ${emissionFactorSample},
    material.clearcoatFactors.y, ${emissionRoughnessSample}, clearcoatNormal, normalizedView, normalizedView);
  let linearColor = clamp(linearRadiance + layeredEmission, vec3<f32>(0.0), vec3<f32>(65504.0));`;
      shader = shader.slice(0, coatStart) + emission + shader.slice(coatEnd + finalMarker.length);
    }
  }
  if (shader.includes('scene.lightRadiance.rgb,\n    distanceToLight')) {
    throw new TerraPatchGiPbrBridgeError('legacy single-light direct path was not replaced');
  }
  return shader;
}

function mapPatchIndicesToSurfaceSamples(
  rasterScene: TerraPatchGiPbrRasterScene,
  input: readonly number[] | undefined,
): void {
  const patchCount = rasterScene.patchCount;
  if (input !== undefined && (!Array.isArray(input) || input.length !== patchCount)) {
    throw new TerraPatchGiPbrBridgeError('surfaceSampleIndexByPatch must contain one index for every patch');
  }
  const mapping = new Uint32Array(patchCount);
  const seen = new Uint8Array(patchCount);
  for (let patchIndex = 0; patchIndex < patchCount; patchIndex += 1) {
    const sampleIndex = input === undefined ? patchIndex : input[patchIndex];
    if (!Number.isSafeInteger(sampleIndex) || sampleIndex! < 0 || sampleIndex! >= patchCount ||
        seen[sampleIndex!] !== 0) {
      throw new TerraPatchGiPbrBridgeError('surfaceSampleIndexByPatch must be a bijection over the sample list');
    }
    mapping[patchIndex] = sampleIndex!;
    seen[sampleIndex!] = 1;
  }
  for (const draw of rasterScene.draws) {
    for (let index = 0; index < draw.patchIndices.length; index += 1) {
      const patchIndex = draw.patchIndices[index]!;
      if (patchIndex >= mapping.length) {
        throw new TerraPatchGiPbrBridgeError('raster triangle references a patch outside the sample map');
      }
      draw.patchIndices[index] = mapping[patchIndex]!;
    }
  }
}

/**
 * Build exact triangle/sample correspondence synchronously before the async GI
 * submission can yield. There must be one surface sample per patch; by default
 * their order matches patch traversal, or callers provide a bijection from
 * patch index to surfaceSamples index. The light packet is taken from the
 * coordinator's immutable source snapshot used by the one-bounce solve.
 */
export async function submitTerraPatchGiPbrBridgeFrame(
  coordinator: TerraPatchGiGlbGpuFrameCoordinator,
  selectedScene: StaticSceneGLB,
  surfaceSamples: readonly TerraPatchGiSurfaceSample[],
  options: TerraPatchGiPbrBridgeFrameOptions = {},
): Promise<TerraPatchGiPbrBridgeFrame> {
  if (!coordinator || typeof coordinator.submitFrame !== 'function') {
    throw new TerraPatchGiPbrBridgeError('a live GI frame coordinator is required');
  }
  const canonicalLightOptions = snapshotTerraPatchGiPbrBridgeLightOptions(options);
  const expectedPatchCount = prepareViewerPatchGiScene(selectedScene).patches.length;
  const rasterScene = prepareTerraPatchGiPbrRasterScene(selectedScene, expectedPatchCount);
  if (!Array.isArray(surfaceSamples) || surfaceSamples.length !== expectedPatchCount) {
    throw new TerraPatchGiPbrBridgeError('PBR GI bridge requires exactly one surface sample per raster patch');
  }
  mapPatchIndicesToSurfaceSamples(rasterScene, options.surfaceSampleIndexByPatch);
  const giFrame = await coordinator.submitFrame(selectedScene, surfaceSamples, canonicalLightOptions);
  if (rasterScene.patchCount !== giFrame.patchCount ||
      giFrame.surfaceSampleCount !== rasterScene.patchCount ||
      giFrame.directLights.length > TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHTS) {
    throw new TerraPatchGiPbrBridgeError('PBR triangle/sample mapping or direct-light snapshot is inconsistent');
  }
  const directLights = packTerraPatchGiPbrDirectLights(giFrame.directLights);
  return Object.freeze({ rasterScene, giFrame, directLights });
}
