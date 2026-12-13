import assert from 'node:assert/strict';
import test from 'node:test';
import { buildIndexedMeshBvh } from '../src/terra/geometry/mesh-bvh.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfMaterialDescriptors, type GltfMaterialDescriptor } from '../src/terra/gltf/materials/gltf-materials.ts';
import {
  pickViewerAlphaAwareBvhScene,
  type ViewerAlphaBvhPickInstance,
} from '../src/terra/viewer/picking/viewer-alpha-aware-bvh-picking.ts';
import type { ViewerCpuAlphaTexture } from '../src/terra/viewer/picking/viewer-alpha-aware-picking.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

interface FixtureDocument extends Record<string, unknown> {
  materials: Array<Record<string, unknown>>;
  meshes: Array<{ primitives: Array<Record<string, unknown>> }>;
  nodes?: Array<Record<string, unknown>>;
  scenes?: Array<Record<string, unknown>>;
  scene?: number;
  textures?: unknown[];
}

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.length);
  const binLength = align4(bin.length);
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
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(bin, binHeader + 8);
  return bytes;
}

/** Real imported fixture: two overlapping mesh nodes with separate MASK/OPAQUE materials. */
function overlappingAlphaGlb(): Uint8Array {
  const source = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  assert.ok(source.bin);
  const document = source.json as FixtureDocument;
  const sourceMaterial = document.materials[0]!;
  sourceMaterial.alphaMode = 'MASK';
  sourceMaterial.alphaCutoff = 0.5;
  const pbr = sourceMaterial.pbrMetallicRoughness as Record<string, unknown>;
  pbr.baseColorFactor = [1, 1, 1, 0];
  const opaqueMaterial = structuredClone(sourceMaterial);
  opaqueMaterial.alphaMode = 'OPAQUE';
  (opaqueMaterial.pbrMetallicRoughness as Record<string, unknown>).baseColorFactor = [1, 1, 1, 1];
  document.materials.push(opaqueMaterial);

  const firstMesh = document.meshes[0]!;
  document.meshes.push({
    primitives: firstMesh.primitives.map(primitive => ({ ...primitive, material: 1 })),
  });
  document.nodes = [
    { name: 'front-mask', mesh: 0, translation: [0, 0, 0.2] },
    { name: 'rear-opaque', mesh: 1, translation: [0, 0, 0.5] },
  ];
  document.scenes = [{ nodes: [0, 1] }];
  document.scene = 0;
  return packGlb(document, source.bin);
}

interface FixtureScene {
  readonly instances: ViewerAlphaBvhPickInstance[];
  readonly maskMaterial: GltfMaterialDescriptor;
  readonly opaqueMaterial: GltfMaterialDescriptor;
}

function importFixture(): FixtureScene {
  const bytes = overlappingAlphaGlb();
  const parsed = parseGLB(bytes);
  const document = parsed.json;
  const mesh = parseStaticGLB(bytes, {
    sceneHandling: 'external',
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const descriptors = resolveGltfMaterialDescriptors(
    document,
    (document as FixtureDocument).textures?.length ?? 0,
    { textureTransformHandling: 'external' },
  );
  const scene = importGltfScene(document);
  assert.equal(scene.meshInstances.length, 2);
  assert.equal(mesh.primitives.length, 2);

  const primitiveByMesh = new Map(mesh.primitives.map(primitive => [primitive.meshIndex, primitive]));
  const instances = scene.meshInstances.map(instance => {
    const primitive = primitiveByMesh.get(instance.meshIndex);
    assert.ok(primitive);
    const material = descriptors.materials[primitive.materialIndex ?? 0];
    assert.ok(material);
    const bvh = buildIndexedMeshBvh(primitive.positions, primitive.indices);
    return {
      id: instance.nodeIndex === 0 ? 'front-mask' : 'rear-opaque',
      bvh,
      primitive,
      material,
      worldMatrix: instance.node.worldMatrix,
      doubleSided: true,
      frontFace: 'ccw' as const,
    };
  });
  const maskMaterial = descriptors.materials[0]!;
  const opaqueMaterial = descriptors.materials[1]!;
  assert.equal(maskMaterial.parameters.alphaMode, 'MASK');
  assert.equal(opaqueMaterial.parameters.alphaMode, 'OPAQUE');
  return { instances, maskMaterial, opaqueMaterial };
}

function texture(alpha: number): ViewerCpuAlphaTexture {
  const rgba = new Uint8Array(4 * 4 * 4);
  for (let i = 0; i < 16; i += 1) {
    rgba[i * 4] = 128;
    rgba[i * 4 + 1] = 128;
    rgba[i * 4 + 2] = 128;
    rgba[i * 4 + 3] = alpha;
  }
  return {
    textureIndex: 0,
    width: 4,
    height: 4,
    rgba,
    sampler: {
      source: { magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 },
      effective: { magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 },
    },
  };
}

function query(instances: readonly ViewerAlphaBvhPickInstance[], pixels: ViewerCpuAlphaTexture | undefined) {
  return pickViewerAlphaAwareBvhScene({
    cursor: [50, 50],
    viewport: { x: 0, y: 0, width: 100, height: 100 },
    inverseViewProjection: new Float32Array([
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
    ]),
    instances,
    cpuTextures: pixels ? new Map([[pixels.textureIndex, pixels]]) : new Map(),
  });
}

test('actual overlapping GLB MASK with alpha zero continues to the farther OPAQUE node', () => {
  const fixture = importFixture();
  assert.equal(fixture.instances[0]!.id, 'front-mask');
  assert.equal(fixture.instances[1]!.id, 'rear-opaque');

  const result = query(fixture.instances, texture(255));
  assert.equal(result.state, 'hit');
  if (result.state === 'hit') {
    assert.equal(result.hit.instanceId, 'rear-opaque');
    assert.ok(Math.abs(result.hit.distance - 0.5) < 1e-6);
    assert.equal(result.hit.alpha, 1);
  }
});

test('unavailable pixels before a farther OPAQUE hit produce explicit unsupported, not a false hit', () => {
  const fixture = importFixture();
  const result = query(fixture.instances, undefined);
  assert.equal(result.state, 'unsupported');
  if (result.state === 'unsupported') {
    assert.equal(result.instanceId, 'front-mask');
    assert.equal(result.triangleIndex >= 0, true);
    assert.match(result.reason, /CPU base-color texture pixels are unavailable/);
  }
});

test('a known nearer OPAQUE node wins before unresolved MASK pixels behind it', () => {
  const fixture = importFixture();
  const reordered = fixture.instances.map(instance => ({
    ...instance,
    worldMatrix: instance.id === 'front-mask'
      ? new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.5, 1])
      : new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.1, 1]),
  }));
  const result = query(reordered, undefined);
  assert.equal(result.state, 'hit');
  if (result.state === 'hit') assert.equal(result.hit.instanceId, 'rear-opaque');
});

test('all transparent MASK candidates with no opaque layer return miss', () => {
  const fixture = importFixture();
  const result = query(fixture.instances.slice(0, 1), texture(0));
  assert.equal(result.state, 'miss');
});
