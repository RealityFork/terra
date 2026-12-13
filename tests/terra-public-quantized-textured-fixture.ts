import { parseGLB } from '../src/terra/gltf/glb.ts';
import { quantizedTexturedFixture } from './terra-quantized-textured-fixture.ts';

type Variant = 'quantized' | 'float' | 'quantized-no-transform';

/** Matching source scenes with an independently authored FLOAT geometry control. */
export function publicQuantizedTexturedFixture(variant: Variant): Uint8Array {
  const parsed = parseGLB(quantizedTexturedFixture());
  if (!parsed.bin) throw new Error('Fixture binary missing');
  const doc = structuredClone(parsed.json) as any;
  let binary = new Uint8Array(parsed.bin);
  if (variant === 'float') {
    // Explicit glTF normalized integer values, independent of the importer under test.
    const positions = new Float32Array([-1, 0, 0, 1, 0, 0, 0, 1, 0]);
    const normals = new Float32Array([0, 64 / 127, 1, 0, 64 / 127, 1, 0, 64 / 127, 1]);
    const offset = (binary.length + 3) & ~3;
    const next = new Uint8Array(offset + positions.byteLength + normals.byteLength);
    next.set(binary);
    next.set(new Uint8Array(positions.buffer), offset);
    next.set(new Uint8Array(normals.buffer), offset + positions.byteLength);
    binary = next;
    const positionView = doc.bufferViews.length;
    doc.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: positions.byteLength });
    const normalView = doc.bufferViews.length;
    doc.bufferViews.push({ buffer: 0, byteOffset: offset + positions.byteLength, byteLength: normals.byteLength });
    doc.accessors[0] = { bufferView: positionView, componentType: 5126, count: 3, type: 'VEC3', min: [-1, 0, 0], max: [1, 1, 0] };
    doc.accessors[1] = { bufferView: normalView, componentType: 5126, count: 3, type: 'VEC3' };
    doc.extensionsUsed = doc.extensionsUsed.filter((value: string) => value !== 'KHR_mesh_quantization');
    doc.extensionsRequired = doc.extensionsRequired.filter((value: string) => value !== 'KHR_mesh_quantization');
  } else if (variant === 'quantized-no-transform') {
    delete doc.materials[0].pbrMetallicRoughness.baseColorTexture.extensions;
  }
  doc.buffers[0].byteLength = binary.length;
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const padded = Math.ceil(json.length / 4) * 4;
  const bytes = new Uint8Array(28 + padded + binary.length);
  const header = new DataView(bytes.buffer);
  header.setUint32(0, 0x46546c67, true); header.setUint32(4, 2, true); header.setUint32(8, bytes.length, true);
  header.setUint32(12, padded, true); header.setUint32(16, 0x4e4f534a, true);
  bytes.fill(32, 20, 20 + padded); bytes.set(json, 20);
  header.setUint32(20 + padded, binary.length, true); header.setUint32(24 + padded, 0x004e4942, true);
  bytes.set(binary, 28 + padded);
  return bytes;
}
