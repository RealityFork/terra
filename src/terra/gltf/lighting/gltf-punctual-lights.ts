/**
 * Parser/validator for KHR_lights_punctual descriptors and node references.
 * Khronos extension specification: https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_lights_punctual/README.md
 * This module resolves descriptors only; it does not evaluate node transforms or render lights.
 */
export const KHR_LIGHTS_PUNCTUAL = 'KHR_lights_punctual' as const;
export type PunctualLightType = 'directional' | 'point' | 'spot';
export interface PunctualSpot { readonly innerConeAngle: number; readonly outerConeAngle: number; }
export interface PunctualLight {
  readonly index: number;
  readonly name: string;
  readonly type: PunctualLightType;
  readonly color: readonly [number, number, number];
  readonly intensity: number;
  /** Undefined means infinite range, as specified by KHR_lights_punctual. */
  readonly range?: number;
  readonly spot?: PunctualSpot;
}
export interface PunctualLightNodeBinding { readonly nodeIndex: number; readonly lightIndex: number; readonly light: PunctualLight; }
export interface PunctualLightParseResult {
  readonly status: 'absent' | 'parsed';
  readonly required: boolean;
  readonly extensionSupport: ExtensionSupport;
  readonly lights: readonly PunctualLight[];
  readonly nodeBindings: readonly PunctualLightNodeBinding[];
}
export interface ExtensionSupport {
  readonly extensionsUsed: readonly string[];
  readonly extensionsRequired: readonly string[];
  readonly unsupportedOptional: readonly string[];
  readonly unsupportedRequired: readonly string[];
  readonly canLoad: boolean;
}

export class GltfPunctualLightsError extends Error {
  readonly path: string;
  constructor(path: string, message: string) {
    super(`${path}: ${message}`); this.name = 'GltfPunctualLightsError'; this.path = path;
  }
}
type RecordValue = Record<string, unknown>;
const own = (value: object, key: string): boolean => Object.prototype.hasOwnProperty.call(value, key);
function record(value: unknown, path: string): RecordValue {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) throw new GltfPunctualLightsError(path, 'must be an object');
  return value as RecordValue;
}
function array(value: unknown, path: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfPunctualLightsError(path, 'must be an array');
  return value;
}
function finiteNumber(value: unknown, path: string, min: number, max = Number.POSITIVE_INFINITY, minExclusive = false): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || (minExclusive ? value <= min : value < min) || value > max) {
    const relation = minExclusive ? '>' : '>=';
    throw new GltfPunctualLightsError(path, `must be finite and ${relation} ${min}${Number.isFinite(max) ? ` and <= ${max}` : ''}`);
  }
  return value;
}
function stringList(root: RecordValue, key: 'extensionsUsed' | 'extensionsRequired'): string[] {
  const value = root[key];
  if (value === undefined) return [];
  return array(value, `$/${key}`).map((entry, index) => {
    if (typeof entry !== 'string' || entry.length === 0) throw new GltfPunctualLightsError(`$/${key}/${index}`, 'must be a non-empty string');
    return entry;
  });
}

/** Classify extension declarations. Required unknown extensions make loading unsupported. */
export function inspectGltfExtensionSupport(document: unknown, supportedExtensions: ReadonlySet<string> = new Set([KHR_LIGHTS_PUNCTUAL])): ExtensionSupport {
  const root = record(document, '$');
  const used = stringList(root, 'extensionsUsed');
  const required = stringList(root, 'extensionsRequired');
  for (const name of required) if (!used.includes(name)) {
    throw new GltfPunctualLightsError('$/extensionsRequired', `required extension ${name} is missing from extensionsUsed`);
  }
  const usedSet = new Set(used);
  const unsupportedOptional = [...new Set(used.filter((name) => !required.includes(name) && !supportedExtensions.has(name)))];
  const unsupportedRequired = [...new Set(required.filter((name) => !supportedExtensions.has(name)))];
  return { extensionsUsed: [...usedSet], extensionsRequired: [...new Set(required)], unsupportedOptional, unsupportedRequired, canLoad: unsupportedRequired.length === 0 };
}

function parseLight(value: unknown, index: number): PunctualLight {
  const path = `$/extensions/${KHR_LIGHTS_PUNCTUAL}/lights/${index}`;
  const light = record(value, path);
  const type = light.type;
  if (type !== 'directional' && type !== 'point' && type !== 'spot') {
    throw new GltfPunctualLightsError(`${path}/type`, 'must be directional, point, or spot');
  }
  const name = light.name === undefined ? '' : light.name;
  if (typeof name !== 'string') throw new GltfPunctualLightsError(`${path}/name`, 'must be a string');
  let color: [number, number, number] = [1, 1, 1];
  if (light.color !== undefined) {
    const raw = array(light.color, `${path}/color`);
    if (raw.length !== 3) throw new GltfPunctualLightsError(`${path}/color`, 'must contain exactly three components');
    color = raw.map((component, i) => finiteNumber(component, `${path}/color/${i}`, 0, 1)) as [number, number, number];
  }
  const intensity = light.intensity === undefined ? 1 : finiteNumber(light.intensity, `${path}/intensity`, 0);
  let range: number | undefined;
  if (light.range !== undefined) {
    if (type === 'directional') throw new GltfPunctualLightsError(`${path}/range`, 'is only allowed for point and spot lights');
    range = finiteNumber(light.range, `${path}/range`, 0, Number.POSITIVE_INFINITY, true);
  }
  let spot: PunctualSpot | undefined;
  if (type === 'spot') {
    if (!own(light, 'spot')) throw new GltfPunctualLightsError(`${path}/spot`, 'is required for spot lights');
    const rawSpot = record(light.spot, `${path}/spot`);
    const outer = rawSpot.outerConeAngle === undefined ? Math.PI / 4 : finiteNumber(rawSpot.outerConeAngle, `${path}/spot/outerConeAngle`, 0, Math.PI / 2, true);
    const inner = rawSpot.innerConeAngle === undefined ? 0 : finiteNumber(rawSpot.innerConeAngle, `${path}/spot/innerConeAngle`, 0);
    if (inner >= outer) throw new GltfPunctualLightsError(`${path}/spot/innerConeAngle`, 'must be less than outerConeAngle');
    spot = { innerConeAngle: inner, outerConeAngle: outer };
  } else if (own(light, 'spot')) {
    throw new GltfPunctualLightsError(`${path}/spot`, 'is only allowed for spot lights');
  }
  return { index, name, type, color, intensity, ...(range === undefined ? {} : { range }), ...(spot === undefined ? {} : { spot }) };
}

/** Parse extension descriptors and node references without applying transforms or rendering. */
export function parseGltfPunctualLights(document: unknown): PunctualLightParseResult {
  const root = record(document, '$');
  const support = inspectGltfExtensionSupport(root);
  const extensions = root.extensions === undefined ? undefined : record(root.extensions, '$/extensions');
  const hasExtension = extensions !== undefined && own(extensions, KHR_LIGHTS_PUNCTUAL);
  const isUsed = support.extensionsUsed.includes(KHR_LIGHTS_PUNCTUAL);
  const required = support.extensionsRequired.includes(KHR_LIGHTS_PUNCTUAL);
  if (required && !hasExtension) throw new GltfPunctualLightsError('$/extensions', 'required KHR_lights_punctual data is missing');
  if (hasExtension && !isUsed) throw new GltfPunctualLightsError('$/extensionsUsed', 'KHR_lights_punctual data must be declared in extensionsUsed');
  if (!hasExtension) {
    const nodesWithoutDefinitions = root.nodes === undefined ? [] : array(root.nodes, '$/nodes');
    for (let nodeIndex = 0; nodeIndex < nodesWithoutDefinitions.length; nodeIndex += 1) {
      const nodePath = `$/nodes/${nodeIndex}`;
      const node = record(nodesWithoutDefinitions[nodeIndex], nodePath);
      if (node.extensions === undefined) continue;
      const nodeExtensions = record(node.extensions, `${nodePath}/extensions`);
      if (own(nodeExtensions, KHR_LIGHTS_PUNCTUAL)) {
        throw new GltfPunctualLightsError(
          `${nodePath}/extensions/${KHR_LIGHTS_PUNCTUAL}`,
          'cannot reference a light because the root light definitions are missing',
        );
      }
    }
    return { status: 'absent', required, extensionSupport: support, lights: [], nodeBindings: [] };
  }
  const payload = record(extensions![KHR_LIGHTS_PUNCTUAL], `$/extensions/${KHR_LIGHTS_PUNCTUAL}`);
  const lights = array(payload.lights, `$/extensions/${KHR_LIGHTS_PUNCTUAL}/lights`).map(parseLight);
  const nodes = root.nodes === undefined ? [] : array(root.nodes, '$/nodes');
  const nodeBindings: PunctualLightNodeBinding[] = [];
  for (let nodeIndex = 0; nodeIndex < nodes.length; nodeIndex += 1) {
    const nodePath = `$/nodes/${nodeIndex}`;
    const node = record(nodes[nodeIndex], nodePath);
    if (node.extensions === undefined) continue;
    const nodeExtensions = record(node.extensions, `${nodePath}/extensions`);
    if (!own(nodeExtensions, KHR_LIGHTS_PUNCTUAL)) continue;
    const lightExtension = record(nodeExtensions[KHR_LIGHTS_PUNCTUAL], `${nodePath}/extensions/${KHR_LIGHTS_PUNCTUAL}`);
    const lightIndex = lightExtension.light;
    if (!Number.isSafeInteger(lightIndex) || (lightIndex as number) < 0 || (lightIndex as number) >= lights.length) {
      throw new GltfPunctualLightsError(`${nodePath}/extensions/${KHR_LIGHTS_PUNCTUAL}/light`, 'must reference an existing light index');
    }
    nodeBindings.push({ nodeIndex, lightIndex: lightIndex as number, light: lights[lightIndex as number]! });
  }
  return { status: 'parsed', required, extensionSupport: support, lights, nodeBindings };
}
