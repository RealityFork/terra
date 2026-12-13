import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR, gltfDielectricF0FromIor } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import {
  prepareTerraStaticRendererIorClearcoatScenePlan,
  TerraStaticRendererIorClearcoatPlanLifecycle,
  type TerraStaticRendererIorClearcoatPlanContext,
} from '../src/terra/renderer/static/static-renderer-ior-clearcoat-plan.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

const context: TerraStaticRendererIorClearcoatPlanContext = {
  renderPath: 'direct',
  lightingPath: 'single-punctual',
  punctualLightCount: 1,
  shadowPath: 'none',
  deformed: false,
};

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

function encodeGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(bin.byteLength);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const result = new Uint8Array(total);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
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

function makeIorClearcoatGlb(options: {
  readonly ior?: number;
  readonly alphaMode?: string;
  readonly doubleSided?: boolean;
  readonly baseColorTexture?: boolean;
  readonly unknownExtension?: boolean;
} = {}): Uint8Array {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  if (!parsed.bin) throw new Error('base GLB fixture must have a BIN chunk');
  const document = structuredClone(parsed.json) as Record<string, any>;
  const material = document.materials[0] as Record<string, any>;
  delete material.pbrMetallicRoughness?.baseColorTexture;
  delete material.pbrMetallicRoughness?.metallicRoughnessTexture;
  delete material.normalTexture;
  delete material.occlusionTexture;
  delete material.emissiveTexture;
  if (options.baseColorTexture) {
    document.textures = [{}];
    material.pbrMetallicRoughness ??= {};
    material.pbrMetallicRoughness.baseColorTexture = { index: 0 };
  } else {
    delete document.textures;
    delete document.images;
    delete document.samplers;
  }
  material.alphaMode = options.alphaMode ?? 'OPAQUE';
  material.doubleSided = options.doubleSided ?? false;
  material.extensions = {
    [KHR_MATERIALS_IOR]: { ior: options.ior ?? 1.5 },
    [KHR_MATERIALS_CLEARCOAT]: { clearcoatFactor: 0.65, clearcoatRoughnessFactor: 0.3 },
    ...(options.unknownExtension ? { KHR_materials_specular: {} } : {}),
  };
  const used = new Set<string>([KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT]);
  document.extensionsUsed = [...used];
  document.extensionsRequired = [...used];

  const secondMaterial = structuredClone(material) as Record<string, any>;
  delete secondMaterial.extensions;
  delete secondMaterial.pbrMetallicRoughness?.baseColorTexture;
  secondMaterial.alphaMode = 'OPAQUE';
  secondMaterial.doubleSided = false;
  document.materials.push(secondMaterial);

  const firstMesh = structuredClone(document.meshes[0]) as Record<string, any>;
  firstMesh.primitives[0].material = 0;
  const secondMesh = structuredClone(firstMesh);
  secondMesh.primitives[0].material = 1;
  document.meshes = [firstMesh, secondMesh];
  document.nodes = [{ mesh: 0 }, { mesh: 1 }];
  document.scenes = [{ nodes: [0] }, { nodes: [1] }];
  document.scene = 0;
  return encodeGlb(document, parsed.bin);
}

function baseRows(): ReadonlyMap<number | null, Float32Array> {
  return new Map([
    [null, new Float32Array(40)],
    [0, new Float32Array(40)],
    [1, new Float32Array(40)],
  ]);
}

function parseScene(glb: Uint8Array, sceneIndex = 0, textureHandling?: 'external') {
  return parseStaticSceneGLB(glb, sceneIndex, {
    iorClearcoatHandling: 'external',
    ...(textureHandling ? { textureHandling } : {}),
  });
}

test('default parser/resolver reject IOR and clearcoat; explicit external handling validates actual GLB data', () => {
  const glb = makeIorClearcoatGlb();
  assert.throws(() => parseStaticSceneGLB(glb), /Unsupported required glTF extension/);
  const document = parseGLB(glb).json;
  assert.throws(() => resolveGltfMaterialDescriptors(document, 0), /extensions are unsupported/);

  const scene = parseScene(glb);
  const resolved = resolveGltfMaterialDescriptors(document, 0, { iorClearcoatHandling: 'external' });
  assert.equal(scene.primitives.length, 2);
  assert.equal(scene.scene.meshInstances.length, 1);
  assert.equal(resolved.materials.length, 2);
  assert.equal(resolved.materials[0]!.parameters.alphaMode, 'OPAQUE');
});

test('selected-scene gate creates 192-byte rows only for the selected extension-bearing scene', () => {
  const glb = makeIorClearcoatGlb({ ior: 1.33 });
  const document = parseGLB(glb).json;
  const sceneA = parseScene(glb, 0);
  const sceneB = parseScene(glb, 1);

  const planA = prepareTerraStaticRendererIorClearcoatScenePlan(document, sceneA, baseRows(), context);
  assert.equal(planA.state, 'ready');
  assert.equal(planA.reason, null);
  assert.equal(planA.rows.length, 1);
  assert.equal(planA.rows[0]!.sourceIndex, 0);
  assert.equal(planA.rows[0]!.material.byteLength, 192);
  assert.equal(planA.rows[0]!.material.values.byteLength, 192);
  assert.equal(planA.rows[0]!.material.values[40], gltfDielectricF0FromIor(1.33));
  assert.equal(planA.rows[0]!.material.values[44], Math.fround(0.65));
  assert.equal(planA.rows[0]!.material.values[45], Math.fround(0.3));

  const planB = prepareTerraStaticRendererIorClearcoatScenePlan(document, sceneB, baseRows(), context);
  assert.deepEqual(planB, { state: 'baseline', reason: null, rows: [] });
});

test('unsupported selected combinations return no rows rather than baseline-fallback data', () => {
  const cased = [
    { glb: makeIorClearcoatGlb({ alphaMode: 'MASK' }), expected: /OPAQUE/ },
    { glb: makeIorClearcoatGlb({ doubleSided: true }), expected: /double-sided/ },
    { glb: makeIorClearcoatGlb({ baseColorTexture: true }), expected: /does not support material textures/ },
    { glb: makeIorClearcoatGlb({ ior: 0 }), expected: /IOR=0/ },
  ];
  for (const item of cased) {
    const parsed = parseScene(item.glb, 0, item.glb === cased[2]!.glb ? 'external' : undefined);
    const plan = prepareTerraStaticRendererIorClearcoatScenePlan(parseGLB(item.glb).json, parsed, baseRows(), context);
    assert.equal(plan.state, 'unsupported');
    assert.match(plan.reason ?? '', item.expected);
    assert.equal(plan.rows.length, 0);
  }

  const shadowFixture = makeIorClearcoatGlb();
  const shadowed = prepareTerraStaticRendererIorClearcoatScenePlan(
    parseGLB(shadowFixture).json,
    parseScene(shadowFixture),
    baseRows(),
    { ...context, shadowPath: 'csm' },
  );
  assert.equal(shadowed.state, 'unsupported');
  assert.match(shadowed.reason ?? '', /shadow composition/);

  assert.throws(() => parseScene(makeIorClearcoatGlb({ unknownExtension: true })), /unsupported material extension/);
});

test('candidate plan lifecycle preserves the active plan on unsupported replacement and clears idempotently', () => {
  const supportedGlb = makeIorClearcoatGlb();
  const active = prepareTerraStaticRendererIorClearcoatScenePlan(
    parseGLB(supportedGlb).json, parseScene(supportedGlb), baseRows(), context,
  );
  const unsupportedGlb = makeIorClearcoatGlb({ ior: 0 });
  const unsupportedPlan = prepareTerraStaticRendererIorClearcoatScenePlan(
    parseGLB(unsupportedGlb).json, parseScene(unsupportedGlb), baseRows(), context,
  );
  const lifecycle = new TerraStaticRendererIorClearcoatPlanLifecycle();
  assert.equal(lifecycle.activePlan, null);
  assert.equal(lifecycle.commit(active), true);
  assert.equal(lifecycle.activePlan, active);
  assert.equal(lifecycle.commit(unsupportedPlan), false);
  assert.equal(lifecycle.activePlan, active);
  lifecycle.clear();
  lifecycle.clear();
  assert.equal(lifecycle.activePlan, null);
});
