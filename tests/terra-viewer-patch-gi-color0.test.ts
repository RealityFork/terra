import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB, type StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareViewerPatchGiSceneWithColor0 } from '../src/terra/viewer/viewer-patch-gi-color0.ts';

type ColorFixture = {
  readonly componentType: 5121 | 5123 | 5126;
  readonly components: 3 | 4;
  readonly rows: readonly (readonly number[])[];
};

function rebuildGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.length / 4) * 4;
  const binLength = Math.ceil(bin.length / 4) * 4;
  const result = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, result.length, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonLength);
  result.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  result.set(bin, binOffset + 8);
  return result;
}

async function glbWithColor0(fixture: ColorFixture): Promise<Uint8Array> {
  const bytes = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const parsed = parseGLB(bytes);
  assert.ok(parsed.bin);
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  const meshes = document.meshes as Array<{ primitives: Array<{ attributes: Record<string, number> }> }>;
  const primitive = meshes[0]!.primitives[0]!;
  const accessors = document.accessors as Array<Record<string, unknown>>;
  const position = accessors[primitive.attributes.POSITION]!;
  const count = position.count as number;
  const componentBytes = fixture.componentType === 5126 ? 4 : fixture.componentType === 5123 ? 2 : 1;
  const byteOffset = Math.ceil(parsed.bin.length / 4) * 4;
  const colorBytes = new Uint8Array(count * fixture.components * componentBytes);
  const data = new DataView(colorBytes.buffer);
  for (let vertex = 0; vertex < count; vertex += 1) {
    const row = fixture.rows[vertex % fixture.rows.length]!;
    for (let channel = 0; channel < fixture.components; channel += 1) {
      const offset = (vertex * fixture.components + channel) * componentBytes;
      const value = row[channel]!;
      if (fixture.componentType === 5126) data.setFloat32(offset, value, true);
      else if (fixture.componentType === 5123) data.setUint16(offset, value, true);
      else data.setUint8(offset, value);
    }
  }
  const bin = new Uint8Array(byteOffset + colorBytes.byteLength);
  bin.set(parsed.bin);
  bin.set(colorBytes, byteOffset);
  const bufferViews = document.bufferViews as Array<Record<string, unknown>>;
  bufferViews.push({ buffer: 0, byteOffset, byteLength: colorBytes.byteLength, target: 34962 });
  const colorAccessor = accessors.length;
  accessors.push({
    bufferView: bufferViews.length - 1,
    componentType: fixture.componentType,
    count,
    type: fixture.components === 3 ? 'VEC3' : 'VEC4',
    ...(fixture.componentType === 5126 ? {} : { normalized: true }),
  });
  primitive.attributes.COLOR_0 = colorAccessor;
  const buffers = document.buffers as Array<Record<string, unknown>>;
  buffers[0]!.byteLength = bin.byteLength;
  return rebuildGlb(document, bin);
}

async function selectedFirstPrimitive(fixture: ColorFixture): Promise<StaticSceneGLB> {
  const parsed = parseStaticSceneGLB(await glbWithColor0(fixture));
  const primitive = parsed.primitives[0]!;
  const instance = parsed.scene.meshInstances.find(item => item.meshIndex === primitive.meshIndex);
  assert.ok(instance, 'source GLB contains a selected instance for the first primitive');
  return {
    ...parsed,
    scene: { ...parsed.scene, meshInstances: [instance] },
    primitives: [primitive],
  };
}

function assertMeanColorMatches(
  plan: ReturnType<typeof prepareViewerPatchGiSceneWithColor0>,
  input: StaticSceneGLB,
): void {
  const source = input.primitives[0]!;
  const attr = source.attributes.COLOR_0!;
  const factor = input.materials[source.materialIndex!]!.baseColorFactor;
  const diffuseWeight = 1 - input.materials[source.materialIndex!]!.metallicFactor;
  assert.equal(plan.giScene.patches.length, source.indices.length / 3);
  assert.equal(plan.color0TriangleCount, source.indices.length / 3);
  assert.equal(plan.preparedScene.primitives.length, source.indices.length / 3);
  assert.ok(plan.preparedScene.primitives.every(item => !Object.hasOwn(item.attributes, 'COLOR_0')));
  for (let triangle = 0; triangle < source.indices.length / 3; triangle += 1) {
    const colorMean = [0, 1, 2].map(channel => {
      const sum = [0, 1, 2].reduce((acc, corner) => {
        const vertex = source.indices[triangle * 3 + corner]!;
        return acc + Math.fround(attr.values[vertex * attr.componentsPerElement + channel]!);
      }, 0);
      return Math.fround(sum / 3);
    });
    for (let channel = 0; channel < 3; channel += 1) {
      const expectedFactor = Math.fround(Math.fround(factor[channel]! * colorMean[channel]!) * diffuseWeight);
      assert.ok(
        Math.abs(plan.giScene.patches[triangle]!.albedo[channel]! - expectedFactor) < 2e-6,
        'triangle ' + triangle + ' channel ' + channel + ' should use the linear vertex-color area mean once',
      );
    }
  }
}

const floatRgb: ColorFixture = {
  componentType: 5126,
  components: 3,
  rows: [
    [1, 0.5, 0.25],
    [0.5, 0, 1],
    [0, 1, 0.5],
    [0.25, 0.75, 0],
  ],
};
const normalizedU8Rgba: ColorFixture = {
  componentType: 5121,
  components: 4,
  rows: [
    [255, 128, 64, 32],
    [128, 0, 255, 64],
    [0, 255, 128, 128],
    [64, 192, 0, 255],
  ],
};
const normalizedU16Rgba: ColorFixture = {
  componentType: 5123,
  components: 4,
  rows: [
    [65535, 32768, 16384, 0],
    [32768, 0, 65535, 16384],
    [0, 65535, 32768, 32768],
    [16384, 49152, 0, 65535],
  ],
};

test('GLB FLOAT VEC3 COLOR_0 uses per-triangle linear RGB area means', async () => {
  const source = await selectedFirstPrimitive(floatRgb);
  const plan = prepareViewerPatchGiSceneWithColor0(source);
  assertMeanColorMatches(plan, source);
});

test('GLB normalized unsigned VEC4 COLOR_0 preserves RGB means and ignores alpha for OPAQUE diffuse GI', async () => {
  const source = await selectedFirstPrimitive(normalizedU8Rgba);
  const plan = prepareViewerPatchGiSceneWithColor0(source);
  assertMeanColorMatches(plan, source);
  const rgbFixture: ColorFixture = {
    ...normalizedU8Rgba,
    components: 3,
    rows: normalizedU8Rgba.rows.map(row => row.slice(0, 3)),
  };
  const rgbPlan = prepareViewerPatchGiSceneWithColor0(await selectedFirstPrimitive(rgbFixture));
  assert.deepEqual(
    plan.giScene.patches.map(patch => [...patch.albedo]),
    rgbPlan.giScene.patches.map(patch => [...patch.albedo]),
    'OPAQUE alpha does not alter diffuse reflectance',
  );
});

test('GLB normalized unsigned-short COLOR_0 is accepted and heterogeneous vertices change patch albedo', async () => {
  const source = await selectedFirstPrimitive(normalizedU16Rgba);
  const plan = prepareViewerPatchGiSceneWithColor0(source);
  assertMeanColorMatches(plan, source);
  assert.notDeepEqual(
    plan.giScene.patches.map(patch => [...patch.albedo]),
    plan.giScene.patches.map(() => [...plan.giScene.patches[0]!.albedo]),
  );
});

test('COLOR_0 subset is bounded and textured materials remain unsupported', async () => {
  const source = await selectedFirstPrimitive(floatRgb);
  assert.throws(() => prepareViewerPatchGiSceneWithColor0(source, { maxPatches: 1 }), /patch\/blocker cap/);
  const textured: StaticSceneGLB = {
    ...source,
    materials: source.materials.map((material, index) => index === source.primitives[0]!.materialIndex
      ? {
        ...material,
        textureInfos: {
          baseColor: { index: 0 }, metallicRoughness: null, normal: null, occlusion: null, emissive: null,
        },
      }
      : material),
  };
  assert.throws(
    () => prepareViewerPatchGiSceneWithColor0(textured),
    /textured materials are unsupported; UVs and texture colors are not sampled/,
  );
});
