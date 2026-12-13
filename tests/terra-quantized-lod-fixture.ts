import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { buildMultiMaterialPrimitiveGlb } from './terra-attribute-aware-lod-multi-primitive-fixture.ts';

export function quantizedGridGlb(nonUnitNormals = false): Uint8Array {
  const source = parseGLB(buildMultiMaterialPrimitiveGlb());
  const parsed = parseStaticSceneGLB(buildMultiMaterialPrimitiveGlb());
  const positions = parsed.primitives[0]!.positions;
  const vertexCount = positions.length / 3;
  const positionOffset = source.bin!.length;
  const normalOffset = positionOffset + vertexCount * 8;
  const binary = new Uint8Array(normalOffset + vertexCount * 4);
  binary.set(source.bin!);
  const buffer = new DataView(binary.buffer);
  const min = [32767, 32767, 32767], max = [-32768, -32768, -32768];
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    for (let axis = 0; axis < 3; axis++) {
      const value = Math.round(positions[vertex * 3 + axis]! / 6 * 32767);
      buffer.setInt16(positionOffset + vertex * 8 + axis * 2, value, true);
      min[axis] = Math.min(min[axis]!, value); max[axis] = Math.max(max[axis]!, value);
    }
    binary[normalOffset + vertex * 4 + 1] = nonUnitNormals ? 64 : 0;
    binary[normalOffset + vertex * 4 + 2] = 127;
  }
  const json = structuredClone(source.json) as Record<string, any>;
  json.extensionsUsed = ['KHR_mesh_quantization']; json.extensionsRequired = ['KHR_mesh_quantization'];
  json.bufferViews.push({ buffer: 0, byteOffset: positionOffset, byteLength: vertexCount * 8, byteStride: 8 });
  const positionView = json.bufferViews.length - 1;
  json.bufferViews.push({ buffer: 0, byteOffset: normalOffset, byteLength: vertexCount * 4, byteStride: 4 });
  const normalView = json.bufferViews.length - 1;
  json.accessors.push({ bufferView: positionView, componentType: 5122, normalized: true, count: vertexCount, type: 'VEC3', min, max });
  const positionAccessor = json.accessors.length - 1;
  json.accessors.push({ bufferView: normalView, componentType: 5120, normalized: true, count: vertexCount, type: 'VEC3' });
  const normalAccessor = json.accessors.length - 1;
  for (const primitive of json.meshes[0].primitives) {
    primitive.attributes.POSITION = positionAccessor;
    primitive.attributes.NORMAL = normalAccessor;
  }
  for (const node of json.nodes) if (node.mesh === 0) node.scale = [6, 9, 3];
  json.buffers[0].byteLength = binary.length;
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const padded = Math.ceil(encoded.length / 4) * 4;
  const glb = new Uint8Array(28 + padded + binary.length);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, glb.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + padded); glb.set(encoded, 20);
  view.setUint32(20 + padded, binary.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  glb.set(binary, 28 + padded);
  return glb;
}
