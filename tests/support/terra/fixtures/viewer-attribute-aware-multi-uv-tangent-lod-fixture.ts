import { parseGLB } from '../../../../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../../../../src/terra/gltf/gltf-static-mesh.ts';
import { createViewerAttributeAwareTangentLodFixtureGlb } from './viewer-attribute-aware-tangent-lod-fixture.ts';

function align4(value: number): number { return (value + 3) & ~3; }

function packGlb(document: Record<string, any>, binary: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(binary.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const output = new Uint8Array(totalLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonLength);
  output.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  output.set(binary, binHeader + 8);
  return output;
}

/** Real self-authored static GLB with explicit tangent-space normal UV0 and MR UV1. */
export function createViewerAttributeAwareMultiUvTangentLodGlb(): Uint8Array {
  const base = createViewerAttributeAwareTangentLodFixtureGlb();
  const parsed = parseGLB(base);
  if (!parsed.bin) throw new Error('tangent fixture GLB has no BIN');
  const primitive = parseStaticGLB(base, {
    sceneHandling: 'external', textureHandling: 'external', textureTransformHandling: 'external',
  }).primitives[0];
  if (!primitive) throw new Error('tangent fixture GLB has no primitive');

  const vertexCount = primitive.positions.length / 3;
  const uv0 = primitive.attributes.TEXCOORD_0!.values;
  const uv1 = new Float32Array(vertexCount * 2);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const u = uv0[vertex * 2]!;
    const v = uv0[vertex * 2 + 1]!;
    const mirroredChart = u > 0.6;
    uv1[vertex * 2] = mirroredChart ? 0.5 + (u - 0.45) * 0.5 : u * 0.6;
    uv1[vertex * 2 + 1] = mirroredChart ? 1 - v : v * 0.6;
  }

  const json = JSON.parse(JSON.stringify(parsed.json)) as Record<string, any>;
  const oldLength = align4(parsed.bin.byteLength);
  const binary = new Uint8Array(oldLength + uv1.byteLength);
  binary.set(parsed.bin);
  binary.set(new Uint8Array(uv1.buffer), oldLength);
  const bufferViews = json.bufferViews as Array<Record<string, unknown>>;
  const accessors = json.accessors as Array<Record<string, unknown>>;
  const uv1BufferView = bufferViews.length;
  bufferViews.push({ buffer: 0, byteOffset: oldLength, byteLength: uv1.byteLength, target: 34962 });
  const uv1Accessor = accessors.length;
  accessors.push({ bufferView: uv1BufferView, componentType: 5126, count: vertexCount, type: 'VEC2' });
  json.meshes[0].primitives[0].attributes.TEXCOORD_1 = uv1Accessor;
  json.meshes[0].primitives[0].material = 0;
  json.materials[0].pbrMetallicRoughness = {
    metallicRoughnessTexture: {
      index: 0,
      texCoord: 0,
      extensions: {
        KHR_texture_transform: {
          offset: [0.125, 0.25],
          rotation: 0.2,
          scale: [0.75, 0.5],
          texCoord: 1,
        },
      },
    },
  };
  json.extensionsUsed = [...new Set([...(json.extensionsUsed ?? []), 'KHR_texture_transform'])];
  json.buffers[0].byteLength = binary.byteLength;
  return packGlb(json, binary);
}
