import { parseGLB } from '../../../../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../../../../src/terra/gltf/gltf-static-mesh.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './viewer-attribute-aware-lod-fixture.ts';
import { PNT_NORMAL_MAP_PNG_BYTES } from './viewer-skinning-pnt-normal-map-fixture.ts';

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

/**
 * Self-authored imported GLB fixture for tangent-aware LOD. It uses the curved,
 * two-chart geometry fixture, adds an embedded normal-map image, and gives the
 * mirrored UV chart an opposite tangent direction/handedness at its seam.
 */
export function createViewerAttributeAwareTangentLodFixtureGlb(): Uint8Array {
  const baseBytes = createViewerAttributeAwareLodFixtureGlb();
  const parsed = parseGLB(baseBytes);
  if (!parsed.bin) throw new Error('base LOD fixture has no BIN chunk');
  const source = parseStaticGLB(baseBytes, {
    sceneHandling: 'external',
    textureHandling: 'external',
    textureTransformHandling: 'external',
  }).primitives[0];
  if (!source) throw new Error('base LOD fixture has no primitive');

  const vertexCount = source.positions.length / 3;
  const uv = source.attributes.TEXCOORD_0!.values;
  const normal = source.normals!;
  const tangents = new Float32Array(vertexCount * 4);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const offset = vertex * 3;
    const tangentOffset = vertex * 4;
    const mirroredChart = uv[vertex * 2]! > 0.6;
    const nx = normal[offset]!, ny = normal[offset + 1]!, nz = normal[offset + 2]!;
    // The normal graph has nz > 0.9. This vector is its analytic +X tangent
    // projection onto the normal plane; reverse U for the second chart.
    const tx = mirroredChart ? -1 : 1;
    const ty = 0;
    const tz = -tx * nx / nz;
    const length = Math.hypot(tx, ty, tz);
    tangents[tangentOffset] = tx / length;
    tangents[tangentOffset + 1] = ty;
    tangents[tangentOffset + 2] = tz / length;
    tangents[tangentOffset + 3] = mirroredChart ? -1 : 1;
  }

  const json = JSON.parse(JSON.stringify(parsed.json)) as Record<string, any>;
  const bufferViews = json.bufferViews as Array<Record<string, unknown>>;
  const accessors = json.accessors as Array<Record<string, unknown>>;
  const meshes = json.meshes as Array<{ primitives: Array<Record<string, any>> }>;
  const binary = new Uint8Array(align4(parsed.bin.byteLength) + tangents.byteLength + PNT_NORMAL_MAP_PNG_BYTES.byteLength);
  binary.set(parsed.bin);
  const tangentOffset = align4(parsed.bin.byteLength);
  binary.set(new Uint8Array(tangents.buffer), tangentOffset);
  const tangentBufferView = bufferViews.length;
  bufferViews.push({
    buffer: 0,
    byteOffset: tangentOffset,
    byteLength: tangents.byteLength,
    target: 34962,
  });
  const tangentAccessor = accessors.length;
  accessors.push({
    bufferView: tangentBufferView,
    componentType: 5126,
    count: vertexCount,
    type: 'VEC4',
  });
  const imageOffset = tangentOffset + tangents.byteLength;
  binary.set(PNT_NORMAL_MAP_PNG_BYTES, imageOffset);
  const imageBufferView = bufferViews.length;
  bufferViews.push({
    buffer: 0,
    byteOffset: imageOffset,
    byteLength: PNT_NORMAL_MAP_PNG_BYTES.byteLength,
  });
  meshes[0]!.primitives[0]!.attributes.TANGENT = tangentAccessor;
  meshes[0]!.primitives[0]!.material = 0;
  json.materials = [{
    name: 'OPAQUE tangent-space normal-map LOD material',
    alphaMode: 'OPAQUE',
    normalTexture: { index: 0, texCoord: 0, scale: 1 },
  }];
  json.images = [{ bufferView: imageBufferView, mimeType: 'image/png' }];
  json.textures = [{ source: 0 }];
  json.buffers[0].byteLength = binary.byteLength;
  return packGlb(json, binary);
}
