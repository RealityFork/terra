import { buildMorphSkinPntGlb } from './gltf-morph-skin-pnt-fixture.ts';
import { parseGLB } from '../../../../src/terra/gltf/glb.ts';

type JsonObject = Record<string, unknown>;

function asObject(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) throw new Error(label + ' is malformed');
  return value as JsonObject;
}
function asArray(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new Error(label + ' is malformed');
  return value;
}

/** Build a small self-contained morph+skin animation GLB for tests. */
export function buildMorphSkinPntAnimatedGlb(options: {
  readonly normalMap?: boolean;
  readonly overflowMorph?: boolean;
  readonly startTime?: number;
  readonly weightStartTime?: number;
  readonly transformStartTime?: number;
  readonly durationSeconds?: number;
  readonly singularEndpointOnly?: boolean;
} = {}): Uint8Array {
  const base = parseGLB(buildMorphSkinPntGlb({ normalMap: options.normalMap, overflowMorph: options.overflowMorph }));
  if (!base.bin) throw new Error('base fixture has no BIN');
  const document = JSON.parse(JSON.stringify(base.json)) as JsonObject;
  const views = asArray(document.bufferViews, 'bufferViews') as JsonObject[];
  const accessors = asArray(document.accessors, 'accessors') as JsonObject[];
  const chunks: Uint8Array[] = [new Uint8Array(base.bin)];
  let binLength = base.bin.byteLength;
  const append = (values: Float32Array, type: 'SCALAR' | 'VEC3' | 'VEC4', count: number, bounds?: [number, number]): number => {
    const padding = (4 - (binLength & 3)) & 3;
    if (padding) { chunks.push(new Uint8Array(padding)); binLength += padding; }
    const viewIndex = views.length;
    views.push({ buffer: 0, byteOffset: binLength, byteLength: values.byteLength });
    chunks.push(new Uint8Array(values.buffer, values.byteOffset, values.byteLength).slice());
    const accessorIndex = accessors.length;
    accessors.push({
      bufferView: viewIndex,
      componentType: 5126,
      count,
      type,
      ...(bounds ? { min: [bounds[0]], max: [bounds[1]] } : {}),
    });
    binLength += values.byteLength;
    return accessorIndex;
  };
  const defaultStartTime = options.startTime ?? 0;
  const durationSeconds = options.durationSeconds ?? 1;
  if (!Number.isFinite(durationSeconds) || durationSeconds <= 0) {
    throw new Error('fixture durationSeconds must be finite and positive');
  }
  const appendTimes = (startTime: number, label: string): number => {
    if (!Number.isFinite(startTime) || startTime < 0 || !Number.isFinite(Math.fround(startTime + durationSeconds))) {
      throw new Error('fixture ' + label + ' must be a finite non-negative FLOAT range');
    }
    const endTime = Math.fround(startTime + durationSeconds);
    return append(new Float32Array([Math.fround(startTime), endTime]), 'SCALAR', 2, [Math.fround(startTime), endTime]);
  };
  const weightTimes = appendTimes(options.weightStartTime ?? defaultStartTime, 'weightStartTime');
  const transformTimes = appendTimes(options.transformStartTime ?? defaultStartTime, 'transformStartTime');
  const weightsA = append(new Float32Array(options.overflowMorph ? [0, 0, 0, 0.5] : [0, 0, 1, 0.5]), 'SCALAR', 4);
  const translationA = append(new Float32Array([0, 0, 0, 0.4, 0, 0]), 'VEC3', 2);
  const rotationA = append(new Float32Array([0, 0, 0, 1, 0, 0, Math.SQRT1_2, Math.SQRT1_2]), 'VEC4', 2);
  const scaleA = append(new Float32Array([1, 1, 1, 1.2, 0.8, 1]), 'VEC3', 2);

  const weightsB = append(new Float32Array(options.overflowMorph ? [0, 0, 0, 0.75] : [0, 0, 0.25, 0.75]), 'SCALAR', 4);
  const translationB = append(new Float32Array([0, 0, 0, -0.2, 0.1, 0]), 'VEC3', 2);
  const rotationB = append(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]), 'VEC4', 2);
  const scaleB = append(new Float32Array([1, 1, 1, 0.9, 1.1, 1]), 'VEC3', 2);

  const weightsBad = append(new Float32Array([0, 0, 0, 0]), 'SCALAR', 4);
  const translationBad = append(new Float32Array([0, 0, 0, 0.1, 0, 0]), 'VEC3', 2);
  const rotationBad = append(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]), 'VEC4', 2);
  const scaleBad = append(new Float32Array([1, 1, 1, options.singularEndpointOnly ? 0 : -1, 1, 1]), 'VEC3', 2);

  // Each clip has independent samplers; weight and TRS timelines can be offset for regression coverage.
  const makeClip = (name: string, weightAccessor: number, translationAccessor: number, rotationAccessor: number, scaleAccessor: number): JsonObject => ({
    name,
    samplers: [
      { input: weightTimes, output: weightAccessor, interpolation: 'LINEAR' },
      { input: transformTimes, output: translationAccessor, interpolation: 'LINEAR' },
      { input: transformTimes, output: rotationAccessor, interpolation: 'LINEAR' },
      { input: transformTimes, output: scaleAccessor, interpolation: 'LINEAR' },
    ],
    channels: [
      { sampler: 0, target: { node: 0, path: 'weights' } },
      { sampler: 1, target: { node: 1, path: 'translation' } },
      { sampler: 2, target: { node: 1, path: 'rotation' } },
      { sampler: 3, target: { node: 1, path: 'scale' } },
    ],
  });
  document.animations = [
    makeClip('Morph and joint turn', weightsA, translationA, rotationA, scaleA),
    makeClip('Alternate pose', weightsB, translationB, rotationB, scaleB),
    makeClip('Singular joint failure', weightsBad, translationBad, rotationBad, scaleBad),
  ];
  const buffers = asArray(document.buffers, 'buffers');
  asObject(buffers[0], 'buffer').byteLength = binLength;
  const bin = new Uint8Array(binLength);
  let offset = 0;
  for (const chunk of chunks) { bin.set(chunk, offset); offset += chunk.byteLength; }
  const jsonBytes = new TextEncoder().encode(JSON.stringify(document));
  const jsonChunk = new Uint8Array((jsonBytes.byteLength + 3) & ~3);
  jsonChunk.fill(0x20);
  jsonChunk.set(jsonBytes);
  const binChunk = new Uint8Array((bin.byteLength + 3) & ~3);
  binChunk.set(bin);
  const total = 12 + 8 + jsonChunk.byteLength + 8 + binChunk.byteLength;
  const glb = new Uint8Array(total);
  const header = new DataView(glb.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, total, true);
  header.setUint32(12, jsonChunk.byteLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  glb.set(jsonChunk, 20);
  const binHeader = 20 + jsonChunk.byteLength;
  header.setUint32(binHeader, binChunk.byteLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binChunk, binHeader + 8);
  return glb;
}
