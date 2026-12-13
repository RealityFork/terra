import assert from 'node:assert/strict';
import test from 'node:test';
import {
  KHR_MATERIALS_UNLIT,
  resolveGltfUnlitMaterialDescriptors,
} from '../src/terra/gltf/materials/gltf-unlit-materials.ts';
import {
  GltfMaterialPipelineError,
  prepareGltfMaterialDrawPlan,
  requireGltfMaterialPipeline,
} from '../src/terra/gltf/materials/gltf-material-pipeline.ts';
import type { StaticMaterial, StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';

function staticMaterial(alphaMode: StaticMaterial['alphaMode'], doubleSided: boolean): StaticMaterial {
  return {
    baseColorFactor: new Float32Array([0.8, 0.6, 0.4, 0.75]),
    metallicFactor: 0,
    roughnessFactor: 1,
    emissiveFactor: new Float32Array([0, 0, 0]),
    alphaMode,
    alphaCutoff: 0.4,
    doubleSided,
  };
}

function primitive(index: number, materialIndex?: number): StaticPrimitive {
  return {
    meshIndex: 0,
    primitiveIndex: index,
    mode: 4,
    positions: new Float32Array(9),
    normals: null,
    indices: new Uint32Array([0, 1, 2]),
    attributes: {},
    ...(materialIndex === undefined ? {} : { materialIndex }),
  };
}

test('mixed material draw plan routes unlit and PBR independently and retains alpha/culling state', () => {
  const document = {
    extensionsUsed: [KHR_MATERIALS_UNLIT],
    materials: [
      {
        pbrMetallicRoughness: { baseColorFactor: [0.8, 0.6, 0.4, 0.75] },
        alphaMode: 'MASK',
        alphaCutoff: 0.4,
        doubleSided: true,
        extensions: { [KHR_MATERIALS_UNLIT]: {} },
      },
      {
        pbrMetallicRoughness: { baseColorFactor: [0.2, 0.5, 0.9, 1], metallicFactor: 0 },
        alphaMode: 'BLEND',
        doubleSided: false,
      },
    ],
  };
  const descriptors = resolveGltfUnlitMaterialDescriptors(document);
  const scene = {
    materials: [staticMaterial('MASK', true), staticMaterial('BLEND', false)],
    primitives: [primitive(0, 0), primitive(1, 1), primitive(2)],
  };

  const plan = prepareGltfMaterialDrawPlan(document, scene, descriptors);
  assert.deepEqual(plan.map(draw => draw.pipelineKey), [
    'unlit:MASK:double',
    'pbr:BLEND:single',
    'pbr:OPAQUE:single',
  ]);
  assert.equal(plan[0]!.alphaMode, 'MASK');
  assert.equal(plan[0]!.doubleSided, true);
  assert.equal(plan[1]!.alphaMode, 'BLEND');
  assert.equal(plan[1]!.doubleSided, false);

  const selected = requireGltfMaterialPipeline(plan[0]!, new Map([
    ['unlit:MASK:double', 'unlit-mask-pipeline'],
    ['pbr:BLEND:single', 'pbr-blend-pipeline'],
  ]));
  assert.equal(selected, 'unlit-mask-pipeline');
});

test('missing unlit pipeline fails closed instead of falling through to an available PBR pipeline', () => {
  const document = {
    extensionsUsed: [KHR_MATERIALS_UNLIT],
    materials: [{
      pbrMetallicRoughness: {},
      extensions: { [KHR_MATERIALS_UNLIT]: {} },
    }],
  };
  const descriptors = resolveGltfUnlitMaterialDescriptors(document);
  const plan = prepareGltfMaterialDrawPlan(document, {
    materials: [staticMaterial('OPAQUE', false)],
    primitives: [primitive(0, 0)],
  }, descriptors);
  assert.throws(
    () => requireGltfMaterialPipeline(plan[0]!, new Map([['pbr:OPAQUE:single', 'pbr']])),
    /refusing a different material fallback/,
  );
});

test('descriptor/source mismatch and invalid primitive material references are rejected', () => {
  const document = {
    extensionsUsed: [KHR_MATERIALS_UNLIT],
    materials: [{
      pbrMetallicRoughness: {},
      extensions: { [KHR_MATERIALS_UNLIT]: {} },
    }],
  };
  const descriptors = resolveGltfUnlitMaterialDescriptors(document);
  assert.throws(() => prepareGltfMaterialDrawPlan(document, {
    materials: [staticMaterial('OPAQUE', false)],
    primitives: [primitive(0, 0)],
  }, { materials: [null] }), GltfMaterialPipelineError);
  assert.throws(() => prepareGltfMaterialDrawPlan(document, {
    materials: [staticMaterial('OPAQUE', false)],
    primitives: [primitive(0, 4)],
  }, descriptors), /missing material/);
  assert.throws(() => prepareGltfMaterialDrawPlan({
    ...document,
    extensionsUsed: [],
  }, {
    materials: [staticMaterial('OPAQUE', false)],
    primitives: [primitive(0, 0)],
  }, descriptors), /missing from extensionsUsed/);
});
