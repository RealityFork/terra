import { parseGLB } from '../../../../src/terra/gltf/glb.ts';
import { buildMorphAnimationDemoGLB } from './gltf-morph-demo.ts';

type JsonRecord = Record<string, unknown>;

function record(value: unknown, label: string): JsonRecord {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error(label + ' must be an object');
  }
  return value as JsonRecord;
}

function align4(value: number): number {
  return (value + 3) & ~3;
}

/** Build the normal morph animation fixture with a base normalized UBYTE VEC4 COLOR_0 accessor. */
export function buildMorphColorAnimationDemoGLB(): Uint8Array {
  const parsed = parseGLB(buildMorphAnimationDemoGLB());
  if (!parsed.bin) throw new Error('Morph demo fixture has no BIN chunk.');
  const document = JSON.parse(JSON.stringify(parsed.json)) as JsonRecord;
  const buffers = document.buffers as JsonRecord[];
  const bufferViews = document.bufferViews as JsonRecord[];
  const accessors = document.accessors as JsonRecord[];
  const meshes = document.meshes as JsonRecord[];
  const oldLength = buffers[0]?.byteLength;
  if (typeof oldLength !== 'number' || !Number.isSafeInteger(oldLength) || oldLength < 0 || oldLength > parsed.bin.byteLength) {
    throw new Error('Morph demo fixture has an invalid buffers[0].byteLength.');
  }

  const colors = new Uint8Array([
    255, 48, 32, 255,
    255, 180, 24, 220,
    48, 240, 40, 192,
    32, 128, 255, 160,
    255, 64, 224, 128,
    40, 220, 224, 96,
    240, 240, 32, 64,
    48, 64, 240, 32,
    240, 48, 128, 0,
  ]);
  const colorOffset = align4(oldLength);
  const binLength = colorOffset + colors.byteLength;
  const bin = new Uint8Array(align4(binLength));
  bin.set(parsed.bin.subarray(0, oldLength));
  bin.set(colors, colorOffset);
  buffers[0] = { ...buffers[0], byteLength: binLength };
  const bufferViewIndex = bufferViews.length;
  bufferViews.push({ buffer: 0, byteOffset: colorOffset, byteLength: colors.byteLength });
  const colorAccessorIndex = accessors.length;
  accessors.push({
    bufferView: bufferViewIndex,
    componentType: 5121,
    normalized: true,
    count: 9,
    type: 'VEC4',
  });
  const mesh = record(meshes[0], 'meshes[0]');
  const primitives = mesh.primitives as JsonRecord[];
  const primitive = record(primitives[0], 'meshes[0].primitives[0]');
  primitive.attributes = {
    ...record(primitive.attributes, 'primitive.attributes'),
    COLOR_0: colorAccessorIndex,
  };

  const jsonBytes = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(jsonBytes.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + bin.byteLength;
  const output = new Uint8Array(totalLength);
  const header = new DataView(output.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, totalLength, true);
  header.setUint32(12, jsonLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonLength);
  output.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  header.setUint32(binHeader, bin.byteLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  output.set(bin, binHeader + 8);
  return output;
}
