import { parseGLB } from '../../../../src/terra/gltf/glb.ts';
import { createViewerSkinningShowcaseGlbFixture } from './viewer-skinning-showcase-fixture.ts';

type JsonRecord = Record<string, unknown>;

function record(value: unknown, label: string): JsonRecord {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error(label + ' must be an object');
  }
  return value as JsonRecord;
}

function aligned4(value: number): number {
  return (value + 3) & ~3;
}

function appendFloatColors(
  colorRows: readonly (readonly number[])[],
  bin: Uint8Array,
  initialLength: number,
  bufferViews: JsonRecord[],
  accessors: JsonRecord[],
): { bin: Uint8Array; accessorIndex: number; byteLength: number } {
  const vertexCount = colorRows.length;
  if (vertexCount === 0 || colorRows.some((row) => row.length !== 4 ||
      row.some((component) => !Number.isFinite(component) || component < 0 || component > 1))) {
    throw new Error('Color fixture rows must be finite RGBA values in [0, 1].');
  }
  const byteOffset = aligned4(initialLength);
  const byteLength = vertexCount * 4 * Float32Array.BYTES_PER_ELEMENT;
  const next = new Uint8Array(byteOffset + byteLength);
  next.set(bin);
  const view = new DataView(next.buffer);
  colorRows.forEach((row, vertex) => row.forEach((component, channel) => {
    view.setFloat32(byteOffset + (vertex * 4 + channel) * 4, component, true);
  }));
  const bufferViewIndex = bufferViews.length;
  bufferViews.push({ buffer: 0, byteOffset, byteLength });
  const accessorIndex = accessors.length;
  accessors.push({ bufferView: bufferViewIndex, componentType: 5126, count: vertexCount, type: 'VEC4' });
  return { bin: next, accessorIndex, byteLength: byteOffset + byteLength };
}

/** Build the two-object skinning showcase with authored per-vertex COLOR_0. */
export function createViewerSkinningColorGlbFixture(): Uint8Array {
  const parsed = parseGLB(createViewerSkinningShowcaseGlbFixture());
  if (!parsed.bin) throw new Error('Skinning showcase fixture has no BIN chunk.');
  const document = JSON.parse(JSON.stringify(parsed.json)) as JsonRecord;
  const buffers = document.buffers as JsonRecord[];
  const bufferViews = document.bufferViews as JsonRecord[];
  const accessors = document.accessors as JsonRecord[];
  const meshes = document.meshes as JsonRecord[];
  const originalLength = buffers[0]?.byteLength;
  if (typeof originalLength !== 'number' || !Number.isSafeInteger(originalLength) ||
      originalLength < 0 || originalLength > parsed.bin.byteLength) {
    throw new Error('Skinning showcase fixture has an invalid buffers[0].byteLength.');
  }

  let bin: Uint8Array<ArrayBufferLike> = new Uint8Array(parsed.bin.subarray(0, originalLength));
  let binLength = originalLength;
  const palettes = [
    [
      [1, 0.12, 0.08, 1], [1, 0.72, 0.08, 1],
      [0.12, 0.9, 0.2, 1], [0.18, 0.3, 1, 1],
    ],
    [
      [0.12, 0.7, 1, 1], [0.72, 0.2, 1, 1],
      [1, 0.25, 0.32, 1], [0.1, 0.95, 0.72, 1],
    ],
  ];
  for (let meshIndex = 0; meshIndex < palettes.length; meshIndex += 1) {
    const result = appendFloatColors(palettes[meshIndex]!, bin, binLength, bufferViews, accessors);
    bin = result.bin;
    binLength = result.byteLength;
    const mesh = record(meshes[meshIndex], 'meshes[' + meshIndex + ']');
    const primitives = mesh.primitives as JsonRecord[];
    const primitive = record(primitives[0], 'meshes[' + meshIndex + '].primitives[0]');
    primitive.attributes = {
      ...record(primitive.attributes, 'primitive.attributes'),
      COLOR_0: result.accessorIndex,
    };
  }
  buffers[0] = { ...buffers[0], byteLength: binLength };

  const materials = document.materials as JsonRecord[];
  for (const materialValue of materials) {
    const material = record(materialValue, 'material');
    const pbr = record(material.pbrMetallicRoughness, 'material.pbrMetallicRoughness');
    pbr.baseColorFactor = [1, 1, 1, 1];
  }

  const jsonBytes = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = aligned4(jsonBytes.byteLength);
  const paddedBin = new Uint8Array(aligned4(bin.byteLength));
  paddedBin.set(bin);
  const totalLength = 12 + 8 + jsonLength + 8 + paddedBin.byteLength;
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
  header.setUint32(binHeader, paddedBin.byteLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  output.set(paddedBin, binHeader + 8);
  return output;
}
