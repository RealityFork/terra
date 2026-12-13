import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import { parseStaticSceneGLB, type StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { StaticMeshError } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  MAX_TERRA_STATIC_IOR_SPECULAR_CLEARCOAT_PLAN_BYTES,
  MAX_TERRA_STATIC_IOR_SPECULAR_CLEARCOAT_PLAN_ROWS,
  prepareTerraStaticIorSpecularClearcoatScenePlan,
} from '../src/terra/renderer/static/static-renderer-ior-specular-clearcoat-plan.ts';
import { createGltfIorSpecularClearcoatFixtureGlb } from './terra-viewer-ior-specular-clearcoat-fixture.ts';

const context = {
  renderPath: 'direct' as const,
  punctualLightCount: 1,
  shadowEnabled: false,
  deformed: false,
};

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(bin.byteLength);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(bin, binOffset + 8);
  return bytes;
}

function buildMixedGlb(options: {
  readonly unknownRequired?: boolean;
  readonly alphaMode?: string;
  readonly doubleSided?: boolean;
  readonly addTexture?: boolean;
  readonly addUnsupportedMaterialExtension?: boolean;
} = {}): Uint8Array {
  const source = parseGLB(createGltfIorSpecularClearcoatFixtureGlb());
  if (!source.bin) throw new Error('base fixture must contain a BIN chunk');
  const document = structuredClone(source.json) as Record<string, any>;
  const base = structuredClone(document.materials[0]) as Record<string, any>;
  delete base.extensions;
  delete base.pbrMetallicRoughness?.baseColorTexture;
  delete base.pbrMetallicRoughness?.metallicRoughnessTexture;
  delete base.normalTexture;
  delete base.occlusionTexture;
  delete base.emissiveTexture;

  const specular = structuredClone(base);
  specular.extensions = {
    [KHR_MATERIALS_IOR]: { ior: 1.33 },
    [KHR_MATERIALS_SPECULAR]: { specularFactor: 0.4, specularColorFactor: [0.75, 0.5, 0.25] },
  };
  const clearcoat = structuredClone(base);
  clearcoat.extensions = {
    [KHR_MATERIALS_IOR]: { ior: 1.4 },
    [KHR_MATERIALS_CLEARCOAT]: { clearcoatFactor: 0.6, clearcoatRoughnessFactor: 0.2 },
  };
  const triple = structuredClone(base);
  triple.extensions = {
    [KHR_MATERIALS_IOR]: { ior: 1.8 },
    [KHR_MATERIALS_SPECULAR]: { specularFactor: 0.55, specularColorFactor: [0.8, 0.6, 0.4] },
    [KHR_MATERIALS_CLEARCOAT]: { clearcoatFactor: 0.7, clearcoatRoughnessFactor: 0.3 },
  };
  for (const material of [base, specular, clearcoat, triple]) {
    material.alphaMode = options.alphaMode ?? 'OPAQUE';
    material.doubleSided = options.doubleSided ?? false;
  }
  if (options.addUnsupportedMaterialExtension) {
    triple.extensions.KHR_materials_transmission = { transmissionFactor: 0.25 };
    document.extensionsUsed = [
      KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT, 'KHR_materials_transmission',
    ];
  } else {
    document.extensionsUsed = [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT];
  }
  document.extensionsRequired = options.unknownRequired
    ? [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT, 'KHR_materials_transmission']
    : [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT];
  if (options.unknownRequired && !document.extensionsUsed.includes('KHR_materials_transmission')) {
    document.extensionsUsed.push('KHR_materials_transmission');
  }
  if (options.addTexture) {
    document.textures = [{ source: 0 }];
    triple.pbrMetallicRoughness ??= {};
    triple.pbrMetallicRoughness.baseColorTexture = { index: 0 };
  } else {
    delete document.textures;
    delete document.images;
  }

  document.materials = [base, specular, clearcoat, triple];
  const sourceMesh = structuredClone(document.meshes[0]) as Record<string, any>;
  const sourcePrimitive = structuredClone(sourceMesh.primitives[0]) as Record<string, any>;
  document.meshes = [0, 1, 2, 3, null].map((materialIndex) => {
    const primitive = structuredClone(sourcePrimitive);
    if (materialIndex === null) delete primitive.material;
    else primitive.material = materialIndex;
    return { ...structuredClone(sourceMesh), primitives: [primitive] };
  });
  document.nodes = [0, 1, 2, 3, 4].map((mesh) => ({ mesh }));
  document.scenes = [{ nodes: [0, 1, 2, 3, 4] }, { nodes: [0] }];
  document.scene = 0;
  return packGlb(document, source.bin);
}

function baseRows(count = 4): ReadonlyMap<number | null, Float32Array> {
  const rows = new Map<number | null, Float32Array>([[null, new Float32Array(40)]]);
  for (let index = 0; index < count; index += 1) {
    rows.set(index, Float32Array.from({ length: 40 }, (_unused, component) =>
      Math.fround((index + 1) * 0.01 + component * 0.001)));
  }
  return rows;
}

function parse(glb: Uint8Array, sceneIndex?: number): StaticSceneGLB {
  return parseStaticSceneGLB(glb, sceneIndex, { iorSpecularClearcoatHandling: 'external' });
}

test('actual required-extension GLB selects mixed 160/176/192/208 rows for selected mesh instances', () => {
  const glb = buildMixedGlb();
  assert.throws(() => parseStaticSceneGLB(glb), /Unsupported required glTF extension/);
  const imported = parse(glb);
  assert.equal(imported.scene.meshInstances.length, 5);
  assert.equal(imported.primitives.length, 5);
  assert.equal(imported.materials.length, 4);

  const document = parseGLB(glb).json as Record<string, unknown>;
  const plan = prepareTerraStaticIorSpecularClearcoatScenePlan(document, imported, baseRows(), context);
  assert.equal(plan.state, 'ready');
  assert.equal(plan.reason, null);
  assert.deepEqual(plan.rowCounts, {
    'baseline-160': 2,
    'ior-specular-176': 1,
    'ior-clearcoat-192': 1,
    'ior-specular-clearcoat-208': 1,
  });
  assert.equal(plan.totalBytes, 896);
  assert.deepEqual(plan.rows.map((row) => [row.sourceIndex, row.variant, row.byteLength]), [
    [0, 'baseline-160', 160],
    [1, 'ior-specular-176', 176],
    [2, 'ior-clearcoat-192', 192],
    [3, 'ior-specular-clearcoat-208', 208],
    [null, 'baseline-160', 160],
  ]);
  const combined = plan.rows[3]!;
  assert.equal(combined.values.byteLength, 208);
  assert.equal(combined.values[43], Math.fround(0.55), 'specular F90 occupies the vec4 tail alpha');
  assert.equal(combined.values[48], Math.fround(0.7), 'clearcoat factors begin after the preserved 192-byte tail');
  assert.equal(combined.values[49], Math.fround(0.3));
});

test('selected scene controls which material rows are planned', () => {
  const glb = buildMixedGlb();
  const document = parseGLB(glb).json as Record<string, unknown>;
  const selectedBaseline = parse(glb, 1);
  const plan = prepareTerraStaticIorSpecularClearcoatScenePlan(document, selectedBaseline, baseRows(), context);
  assert.equal(plan.state, 'baseline');
  assert.deepEqual(plan.rows, []);
  assert.equal(plan.totalBytes, 0);
});

test('parser rejects unsupported extensions and material modes while accepting compatible mixed options', () => {
  assert.throws(() => parseStaticSceneGLB(buildMixedGlb({ unknownRequired: true }), undefined, {
    iorSpecularClearcoatHandling: 'external',
  }), /Unsupported required glTF extension/);
  assert.throws(() => parseStaticSceneGLB(buildMixedGlb({ alphaMode: 'MASK' }), undefined, {
    iorSpecularClearcoatHandling: 'external',
  }), /OPAQUE/);
  assert.throws(() => parseStaticSceneGLB(buildMixedGlb({ doubleSided: true }), undefined, {
    iorSpecularClearcoatHandling: 'external',
  }), /double-sided/);
  assert.throws(() => parseStaticSceneGLB(buildMixedGlb({ addTexture: true }), undefined, {
    iorSpecularClearcoatHandling: 'external',
    textureHandling: 'external',
  }), /textures/);
  const mixed = parseStaticSceneGLB(buildMixedGlb(), undefined, {
    iorSpecularClearcoatHandling: 'external',
    iorSpecularHandling: 'external',
  });
  assert.equal(mixed.materials.length, 4, 'explicit combined and specular routes can coexist');
  assert.throws(() => parseStaticSceneGLB(buildMixedGlb({ addUnsupportedMaterialExtension: true }), undefined, {
    iorSpecularClearcoatHandling: 'external',
  }), /unsupported/);
});

test('scene planner returns empty fail-closed plans for unsupported context and invalid base rows', () => {
  const glb = buildMixedGlb();
  const document = parseGLB(glb).json as Record<string, unknown>;
  const imported = parse(glb);
  for (const [badContext, expected] of [
    [{ ...context, renderPath: 'ibl' as const }, /direct/],
    [{ ...context, punctualLightCount: 2 }, /exactly one/],
    [{ ...context, shadowEnabled: true }, /shadow/],
    [{ ...context, deformed: true }, /deformation/],
  ] as const) {
    const plan = prepareTerraStaticIorSpecularClearcoatScenePlan(document, imported, baseRows(), badContext);
    assert.equal(plan.state, 'unsupported');
    assert.match(plan.reason ?? '', expected);
    assert.equal(plan.rows.length, 0);
  }
  const invalid = new Map(baseRows());
  invalid.set(0, Float32Array.from({ length: 40 }, (_unused, index) => index === 3 ? Infinity : 0));
  const invalidPlan = prepareTerraStaticIorSpecularClearcoatScenePlan(document, imported, invalid, context);
  assert.equal(invalidPlan.state, 'unsupported');
  assert.match(invalidPlan.reason ?? '', /finite/);
  assert.equal(invalidPlan.totalBytes, 0);
});

test('row count and output byte budgets reject large scenes before row packing', () => {
  const count = Math.ceil(MAX_TERRA_STATIC_IOR_SPECULAR_CLEARCOAT_PLAN_BYTES / 176) + 1;
  assert.ok(count < MAX_TERRA_STATIC_IOR_SPECULAR_CLEARCOAT_PLAN_ROWS);
  const materials = Array.from({ length: count }, () => ({
    extensions: {
      [KHR_MATERIALS_IOR]: { ior: 1.5 },
      [KHR_MATERIALS_SPECULAR]: { specularFactor: 0.5 },
    },
  }));
  const document = {
    materials,
    extensionsUsed: [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR],
    extensionsRequired: [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR],
  };
  const meshInstances = Array.from({ length: count }, (_unused, meshIndex) => ({ meshIndex }));
  const primitives = Array.from({ length: count }, (_unused, meshIndex) => ({
    meshIndex,
    materialIndex: meshIndex,
  }));
  const parsed = {
    scene: { meshInstances },
    primitives,
    materials: Array.from({ length: count }, () => ({
      alphaMode: 'OPAQUE',
      doubleSided: false,
    })),
  } as unknown as StaticSceneGLB;
  const plan = prepareTerraStaticIorSpecularClearcoatScenePlan(document, parsed, new Map(), context);
  assert.equal(plan.state, 'unsupported');
  assert.match(plan.reason ?? '', /byte budget/);
  assert.equal(plan.rows.length, 0);
  assert.equal(plan.totalBytes, 0);
  assert.ok(MAX_TERRA_STATIC_IOR_SPECULAR_CLEARCOAT_PLAN_BYTES > 0);
});

test('selected material count is capped independently of aggregate row bytes', () => {
  const count = MAX_TERRA_STATIC_IOR_SPECULAR_CLEARCOAT_PLAN_ROWS + 1;
  const materials = Array.from({ length: count }, () => ({
    extensions: {
      [KHR_MATERIALS_IOR]: { ior: 1.5 },
      [KHR_MATERIALS_SPECULAR]: { specularFactor: 0.5 },
    },
  }));
  const document = {
    materials,
    extensionsUsed: [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR],
    extensionsRequired: [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR],
  };
  const parsed = {
    scene: { meshInstances: Array.from({ length: count }, (_unused, meshIndex) => ({ meshIndex })) },
    primitives: Array.from({ length: count }, (_unused, meshIndex) => ({ meshIndex, materialIndex: meshIndex })),
    materials: Array.from({ length: count }, () => ({ alphaMode: 'OPAQUE', doubleSided: false })),
  } as unknown as StaticSceneGLB;
  const plan = prepareTerraStaticIorSpecularClearcoatScenePlan(document, parsed, new Map(), context);
  assert.equal(plan.state, 'unsupported');
  assert.match(plan.reason ?? '', /row count/);
  assert.equal(plan.rows.length, 0);
  assert.equal(plan.totalBytes, 0);
});
