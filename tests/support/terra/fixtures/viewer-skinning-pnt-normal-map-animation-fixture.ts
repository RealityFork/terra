import { parseGLB } from '../../../../src/terra/gltf/glb.ts';
import { buildPntNormalMapGlbSample } from './viewer-skinning-pnt-normal-map-fixture.ts';

function encodeGlb(json: Record<string, unknown>, binary: Uint8Array): Uint8Array {
  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const paddedJson = new Uint8Array((jsonBytes.byteLength + 3) & ~3);
  paddedJson.fill(0x20);
  paddedJson.set(jsonBytes);
  const paddedBinary = new Uint8Array((binary.byteLength + 3) & ~3);
  paddedBinary.set(binary);
  const totalBytes = 12 + 8 + paddedJson.byteLength + 8 + paddedBinary.byteLength;
  const result = new Uint8Array(totalBytes);
  const header = new DataView(result.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, totalBytes, true);
  header.setUint32(12, paddedJson.byteLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  result.set(paddedJson, 20);
  const binaryHeaderOffset = 20 + paddedJson.byteLength;
  header.setUint32(binaryHeaderOffset, paddedBinary.byteLength, true);
  header.setUint32(binaryHeaderOffset + 4, 0x004e4942, true);
  result.set(paddedBinary, binaryHeaderOffset + 8);
  return result;
}

/** Build either the continuous viewer sample or the negative-parity regression asset. */
function buildAnimatedNormalMapGlb(negativeParityEndpoint: boolean): Uint8Array {
  const parsed = parseGLB(buildPntNormalMapGlbSample());
  if (!parsed.bin) throw new Error('PNT source sample has no BIN chunk');
  const json = JSON.parse(JSON.stringify(parsed.json)) as Record<string, unknown>;
  const buffers = json.buffers as Array<Record<string, unknown>>;
  const views = json.bufferViews as Array<Record<string, unknown>>;
  const accessors = json.accessors as Array<Record<string, unknown>>;
  let binary = parsed.bin.slice();

  const appendFloatAccessor = (values: readonly number[], type: 'SCALAR' | 'VEC3', count: number, minMax?: {
    readonly min: readonly number[];
    readonly max: readonly number[];
  }): number => {
    const alignedOffset = (binary.byteLength + 3) & ~3;
    const next = new Uint8Array(alignedOffset + values.length * 4);
    next.set(binary);
    const floats = new Float32Array(values);
    next.set(new Uint8Array(floats.buffer), alignedOffset);
    binary = next;
    const bufferView = views.length;
    views.push({ buffer: 0, byteOffset: alignedOffset, byteLength: values.length * 4 });
    const accessor = accessors.length;
    accessors.push({
      bufferView,
      componentType: 5126,
      count,
      type,
      ...(minMax ? { min: [...minMax.min], max: [...minMax.max] } : {}),
    });
    return accessor;
  };

  const times = appendFloatAccessor([0, 0.5, 1], 'SCALAR', 3, { min: [0], max: [1] });
  const translations = appendFloatAccessor([
    0, 0, 0,
    0.15, 0, 0,
    0.3, 0, 0,
  ], 'VEC3', 3);
  const scales = appendFloatAccessor([
    1, 1, 1,
    1, 1, 1,
    negativeParityEndpoint ? -1 : 1, 1, 1,
  ], 'VEC3', 3);
  buffers[0]!.byteLength = binary.byteLength;
  json.animations = [{
    name: negativeParityEndpoint
      ? 'PNT normal-map translation with unsupported-parity endpoint'
      : 'PNT normal-map positive-parity skin animation',
    samplers: [
      { input: times, output: translations, interpolation: 'LINEAR' },
      { input: times, output: scales, interpolation: 'LINEAR' },
    ],
    channels: [
      { sampler: 0, target: { node: 1, path: 'translation' } },
      { sampler: 1, target: { node: 1, path: 'scale' } },
    ],
  }];
  return encodeGlb(json, binary);
}

/** Animated regression asset with a deliberately invalid negative-parity endpoint. */
export function buildPntAnimatedNormalMapGlbSample(): Uint8Array {
  return buildAnimatedNormalMapGlb(true);
}

/** Viewer demonstration asset; every animated joint pose keeps positive parity. */
export function buildPntAnimatedNormalMapViewerGlbSample(): Uint8Array {
  return buildAnimatedNormalMapGlb(false);
}
