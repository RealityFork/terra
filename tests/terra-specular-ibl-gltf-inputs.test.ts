import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { parseTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';
import { evaluateSpecularSplitSum, integrateSpecularBrdfLut } from '../src/terra/lighting/environment/specular-ibl.ts';

const glb = async (name: string) =>
  new Uint8Array(await readFile(new URL('./fixtures/public/' + name, import.meta.url)));

function stubBitmap(close: () => void): ImageBitmap {
  return { width: 2, height: 2, close } as unknown as ImageBitmap;
}

function srgbToLinear(value: number): number {
  return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
}

test('real metalrough GLB provides a deterministic CPU split-sum material probe', async () => {
  const bytes = await glb('terra-test-metalrough.glb');
  let decodeCount = 0;
  const scene = await parseTexturedSceneGLB(bytes, {
    async createImageBitmap(blob) {
      decodeCount += 1;
      assert.equal(blob.type, 'image/png');
      return stubBitmap(() => {});
    },
  });
  try {
    const material = scene.materialDescriptors.materials[0]!;
    assert.equal(scene.primitives.length, 1);
    assert.deepEqual(Array.from(material.parameters.pbrMetallicRoughness.baseColorFactor), [0.82, 0.9, 1, 1]);
    assert.equal(material.parameters.pbrMetallicRoughness.metallicFactor, 0.85);
    assert.equal(material.parameters.pbrMetallicRoughness.roughnessFactor, 0.72);
    assert.equal(material.parameters.alphaMode, 'OPAQUE');
    assert.deepEqual(material.textures.baseColor, { index: 0, texCoord: 0, colorSpace: 'srgb' });
    assert.deepEqual(material.textures.metallicRoughness, { index: 1, texCoord: 0, colorSpace: 'linear' });
    assert.equal(decodeCount, 1, 'the two texture views share the source image decode');

    // Fixed synthetic texel probe: the importer supplies factors/texture semantics;
    // the actual GPU sampler path is deliberately covered by a separate browser test.
    const baseColorSrgb = [0.5, 0.25, 0.75];
    const vertexColorLinear = [0.8, 0.9, 0.7];
    const mrLinear = { roughnessGreen: 0.4, metallicBlue: 0.6 };
    const baseColor = baseColorSrgb.map((value, i) =>
      material.parameters.pbrMetallicRoughness.baseColorFactor[i]! *
      srgbToLinear(value) * vertexColorLinear[i]!);
    const roughness = material.parameters.pbrMetallicRoughness.roughnessFactor * mrLinear.roughnessGreen;
    const metallic = material.parameters.pbrMetallicRoughness.metallicFactor * mrLinear.metallicBlue;
    const f0 = baseColor.map((value) => 0.04 * (1 - metallic) + value * metallic);
    assert.ok(Math.abs(roughness - 0.288) < 1e-12);
    assert.ok(Math.abs(metallic - 0.51) < 1e-12);
    assert.deepEqual(f0.map((value) => Number(value.toFixed(6))), [0.09121, 0.040617, 0.20614]);

    const lut = integrateSpecularBrdfLut({ width: 8, height: 8, sampleCount: 32 });
    const splitSum = evaluateSpecularSplitSum(lut, 0.7, roughness, f0 as [number, number, number]);
    assert.ok(splitSum.every((value) => Number.isFinite(value) && value >= 0));
    assert.notDeepEqual(splitSum, evaluateSpecularSplitSum(lut, 0.7, roughness, [0.04, 0.04, 0.04]));
  } finally {
    scene.dispose();
  }
});

test('normal comparison GLB provides two linear normal maps and usable tangent frames', async () => {
  const bytes = await glb('terra-test-normal.glb');
  const closed = { count: 0 };
  const scene = await parseTexturedSceneGLB(bytes, {
    async createImageBitmap(blob) {
      assert.equal(blob.type, 'image/png');
      return stubBitmap(() => { closed.count += 1; });
    },
  });
  try {
    assert.equal(scene.primitives.length, 2);
    assert.deepEqual(scene.materialDescriptors.materials.map((material) => material.textures.normal), [
      { index: 0, texCoord: 0, colorSpace: 'linear', scale: 1 },
      { index: 1, texCoord: 0, colorSpace: 'linear', scale: 1 },
    ]);
    for (const primitive of scene.primitives) {
      assert.equal(primitive.attributes.NORMAL?.componentType, 5126);
      assert.equal(primitive.attributes.TANGENT?.componentType, 5126);
      assert.equal(primitive.attributes.TANGENT?.componentsPerElement, 4);
      assert.equal(primitive.attributes.TEXCOORD_0?.componentsPerElement, 2);
    }
  } finally {
    scene.dispose();
  }
  assert.equal(closed.count, 2);
});

test('real alpha-mode GLBs retain MASK cutouts and BLEND materials as separate paths', async () => {
  const maskBytes = await glb('terra-test-alpha-mask.glb');
  const maskJson = parseGLB(maskBytes).json as {
    materials: Array<{ alphaMode: string; alphaCutoff?: number }>;
  };
  const maskScene = await parseTexturedSceneGLB(maskBytes, {
    async createImageBitmap(blob) {
      assert.equal(blob.type, 'image/png');
      return stubBitmap(() => {});
    },
  });
  try {
    assert.equal(maskJson.materials.length, 3);
    assert.deepEqual(maskScene.materialDescriptors.materials.map((material) => material.parameters.alphaMode),
      ['MASK', 'MASK', 'MASK']);
    assert.deepEqual(maskScene.materialDescriptors.materials.map((material) => material.parameters.alphaCutoff),
      [0.5, 0.5, 0.5]);
    assert.deepEqual(maskScene.materialDescriptors.materials.map((material) =>
      material.parameters.pbrMetallicRoughness.baseColorFactor[3]), [1, 1, 0.5]);
  } finally {
    maskScene.dispose();
  }

  const blend = parseAnimatedSceneGLB(await glb('terra-test-blend-animation.glb'));
  assert.deepEqual(blend.materials.map((material) => material.alphaMode), ['OPAQUE', 'BLEND', 'BLEND']);
  assert.equal(blend.materials[0]!.baseColorFactor[3], 1);
  for (const material of blend.materials.slice(1)) {
    assert.ok(Math.abs(material.baseColorFactor[3]! - 0.54) < 1e-6);
  }
});
