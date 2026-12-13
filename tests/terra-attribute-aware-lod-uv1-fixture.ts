import { parseGLB } from '../src/terra/gltf/glb.ts';
import { readAccessor } from '../src/terra/gltf/gltf-accessor.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';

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

function writeFloatAccessor(document: Record<string, any>, binary: Uint8Array, accessorIndex: number, values: Float32Array): void {
  const accessor = document.accessors[accessorIndex];
  const bufferView = document.bufferViews[accessor.bufferView];
  if (accessor.componentType !== 5126 || accessor.count * (accessor.type === 'VEC2' ? 2 : 4) !== values.length) {
    throw new Error('fixture accessor shape mismatch');
  }
  const view = new DataView(binary.buffer, binary.byteOffset, binary.byteLength);
  const offset = bufferView.byteOffset + (accessor.byteOffset ?? 0);
  for (let i = 0; i < values.length; i += 1) view.setFloat32(offset + i * 4, values[i]!, true);
}

/** Self-authored valid GLB derived from the shared two-chart mesh, with two UV sets and UV1 MR override. */
export function buildAttributeAwareLodUv1Glb(): Uint8Array {
  const parsed = parseGLB(buildSharedAttributeAwareLodGlb());
  if (!parsed.bin) throw new Error('base fixture is missing its GLB BIN chunk');
  const document = structuredClone(parsed.json) as Record<string, any>;
  const binary = parsed.bin.slice();
  const primitive = document.meshes[0].primitives[0];
  const attributes = primitive.attributes as Record<string, number>;
  const positionAccessor = readAccessor(document, [binary], attributes.POSITION);
  const uv0Accessor = readAccessor(document, [binary], attributes.TEXCOORD_0);
  const colorAccessor = readAccessor(document, [binary], attributes.COLOR_0);
  const vertexCount = positionAccessor.count;
  const uv0 = Float32Array.from(uv0Accessor.values);
  const colors = Float32Array.from(colorAccessor.values);
  const uv1 = new Float32Array(vertexCount * 2);

  const cohorts = new Map<string, number[]>();
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const offset = vertex * 3;
    const key = positionAccessor.values[offset] + ',' +
      positionAccessor.values[offset + 1] + ',' + positionAccessor.values[offset + 2];
    const list = cohorts.get(key) ?? [];
    list.push(vertex);
    cohorts.set(key, list);
  }
  for (const cohort of cohorts.values()) {
    if (cohort.length < 2) continue;
    const first = cohort[0]!;
    for (const vertex of cohort.slice(1)) {
      uv0.set(uv0.subarray(first * 2, first * 2 + 2), vertex * 2);
      colors.set(colors.subarray(first * 4, first * 4 + 4), vertex * 4);
    }
  }
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    uv1[vertex * 2] = Math.fround(uv0[vertex * 2]! * 0.5 + 0.125);
    uv1[vertex * 2 + 1] = Math.fround(uv0[vertex * 2 + 1]! * 0.75 + 0.0625);
  }
  for (const cohort of cohorts.values()) {
    if (cohort.length < 2) continue;
    const first = cohort[0]!;
    for (let index = 1; index < cohort.length; index += 1) {
      const vertex = cohort[index]!;
      uv1[first * 2] = 0.125;
      uv1[first * 2 + 1] = 0.25;
      uv1[vertex * 2] = 0.875;
      uv1[vertex * 2 + 1] = 0.75;
    }
  }

  writeFloatAccessor(document, binary, attributes.TEXCOORD_0!, uv0);
  writeFloatAccessor(document, binary, attributes.COLOR_0!, colors);

  const uv1Offset = align4(binary.byteLength);
  const extendedBinary = new Uint8Array(uv1Offset + uv1.byteLength);
  extendedBinary.set(binary);
  const uv1View = new DataView(extendedBinary.buffer);
  for (let i = 0; i < uv1.length; i += 1) uv1View.setFloat32(uv1Offset + i * 4, uv1[i]!, true);
  const bufferViewIndex = document.bufferViews.length;
  const accessorIndex = document.accessors.length;
  document.bufferViews.push({
    buffer: 0,
    byteOffset: uv1Offset,
    byteLength: uv1.byteLength,
    target: 34962,
  });
  document.accessors.push({
    bufferView: bufferViewIndex,
    componentType: 5126,
    count: vertexCount,
    type: 'VEC2',
  });
  primitive.attributes.TEXCOORD_1 = accessorIndex;
  primitive.material = 0;
  document.buffers[0].byteLength = extendedBinary.byteLength;
  document.textures = [{ source: 0 }];
  document.images = [{
    uri: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/qikAAAAASUVORK5CYII=',
  }];
  document.materials = [{
    name: 'MR UV1 and emissive UV0 via KHR overrides',
    pbrMetallicRoughness: {
      metallicRoughnessTexture: {
        index: 0,
        texCoord: 0,
        extensions: { KHR_texture_transform: { texCoord: 1, offset: [0.125, 0.25], rotation: 0.2 } },
      },
    },
    emissiveTexture: {
      index: 0,
      texCoord: 1,
      extensions: { KHR_texture_transform: { texCoord: 0, offset: [0.375, 0.125], rotation: -0.35 } },
    },
    emissiveFactor: [0.25, 0.4, 0.65],
  }];
  document.extensionsUsed = ['KHR_texture_transform'];
  return packGlb(document, extendedBinary);
}
