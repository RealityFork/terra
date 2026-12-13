import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { importViewerGlb } from '../src/terra/viewer/viewer-glb-import.ts';
import { createViewerSceneMaterialStage } from '../src/terra/viewer/materials/viewer-scene-material-stage.ts';
import { prepareViewerSceneLoad } from '../src/terra/viewer/viewer-scene-load-preparation.ts';
import { buildViewerTextureTransformFixtureGlb } from './support/terra/fixtures/viewer-texture-transform-fixture.ts';

const importOptions = { gpuMorphEnabled: false, gpuSkinningEnabled: false, textureTransformEnabled: false,
  pbrUv1Enabled: false, normalOcclusionUvEnabled: false, maxStorageBufferBindingSize: 1 << 20 };
async function fixture() {
  const bytes = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const input = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const imported = await importViewerGlb(input, importOptions);
  return { primitive: imported.parsed.primitives[0]!, materials: imported.parsed.materials };
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
function setup(materials: any, extra: any = {}) {
  const buffers: any[] = [], groups: any[] = [];
  const texture = { view: {}, sampler: {}, destroy() {} } as any;
  const normal = { view: {}, sampler: {}, destroy() {} } as any;
  const device: any = {
    createBuffer(descriptor: any) {
      const storage = new ArrayBuffer(descriptor.size);
      return { size: descriptor.size, storage, getMappedRange: () => storage, unmap() {}, destroy() {} };
    },
    createBindGroup(descriptor: any) { groups.push(descriptor); return { descriptor }; },
  };
  const options: any = {
    device, materials, textureDescriptors: [], getTexture: async () => { throw new Error('unexpected texture'); },
    fallbackTexture: texture, fallbackNormalTexture: normal, baseColorUvTransforms: new Map(),
    pbrTextureUvTransforms: new Map(), defaultEmissiveStrength: 1, emissiveStrengthF32: [],
    materialLayout: {}, trackBuffer(buffer: any) { buffers.push(buffer); return buffer; }, isCurrentRequest: () => true,
    ...extra,
  };
  return { options, buffers, groups, texture, normal };
}
const withUsage = async (fn: () => Promise<void>) => {
  const previous = globalThis.GPUBufferUsage;
  (globalThis as any).GPUBufferUsage = { UNIFORM: 64 };
  try { await fn(); } finally { (globalThis as any).GPUBufferUsage = previous; }
};

test('baseline material is cached, owns a 160-byte tracked buffer and binds fallback textures', async () => withUsage(async () => {
  const { primitive, materials } = await fixture();
  const mock = setup(materials);
  const stage = createViewerSceneMaterialStage(mock.options);
  const first = await stage.getMaterial(primitive);
  const second = await stage.getMaterial(primitive);
  assert.equal(first, second);
  assert.equal(mock.buffers.length, 1);
  assert.equal(mock.buffers[0].size, 160);
  const packed = new Float32Array(mock.buffers[0].storage);
  const source = materials[primitive.materialIndex!];
  assert.deepEqual([...packed.slice(0, 4)], [...source.baseColorFactor]);
  assert.equal(packed[8], Math.fround(source.metallicFactor));
  assert.equal(packed[9], Math.fround(source.roughnessFactor));
  assert.equal(packed[12], source.alphaMode === 'MASK' ? 1 : source.alphaMode === 'BLEND' ? 2 : 0);
  assert.equal(mock.groups.length, 1);
  assert.equal(mock.groups[0].entries.length, 11);
  assert.equal(mock.groups[0].entries[1].resource, mock.texture.view);
  assert.equal(mock.groups[0].entries[7].resource, mock.normal.view);
  assert.equal(first.alphaMode, materials[primitive.materialIndex!].alphaMode);
  stage.transferOwnership();
  stage.rollback();
  assert.equal(stage.state, 'transferred');
}));

test('imported transformed texture reaches the viewer material binding and uniforms', async () => withUsage(async () => {
  const previous = globalThis.createImageBitmap;
  (globalThis as any).createImageBitmap = async () => ({ width: 4, height: 4, close() {} });
  let imported: Awaited<ReturnType<typeof importViewerGlb>> | undefined;
  try {
    const bytes = buildViewerTextureTransformFixtureGlb();
    const input = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
    imported = await importViewerGlb(input, { ...importOptions, textureTransformEnabled: true });
    const prepared = prepareViewerSceneLoad({
      parsed: imported.parsed, gltfDocument: imported.gltfDocument,
      hasAnimations: imported.hasAnimations, sceneHasSkins: imported.sceneHasSkins,
      sceneHasMorphTargets: imported.sceneHasMorphTargets, unlitDescriptors: imported.unlitDescriptors,
      textureTransformEnabled: true, pbrUv1Enabled: false, normalOcclusionUvEnabled: false,
      normalOcclusionPipelineReady: false, normalOcclusionPipelineUnavailableReason: '',
      pbrUv1PipelineReady: false, pbrUv1PipelineUnavailableReason: '',
    });
    const primitive = imported.parsed.primitives[0]!;
    const texture = { view: {}, sampler: {} };
    const calls: unknown[] = [];
    const mock = setup(imported.parsed.materials, {
      textureDescriptors: imported.textureDescriptors,
      baseColorUvTransforms: prepared.baseColorUvTransforms,
      getTexture: async (index: number, space: string) => { calls.push([index, space]); return texture; },
    });
    await createViewerSceneMaterialStage(mock.options).getMaterial(primitive);
    assert.deepEqual(calls, [[0, 'srgb']]);
    assert.equal(mock.groups[0].entries[1].resource, texture.view);
    const uniform = new Float32Array(mock.buffers[0].storage);
    const expectedRows = [0, -0.5, 0.25, 0, 0.5, 0, 0.25, 0];
    for (let index = 0; index < expectedRows.length; index += 1) {
      assert.ok(Math.abs(uniform[16 + index]! - expectedRows[index]!) < 1e-6);
    }
  } finally {
    imported?.textureScene?.dispose();
    (globalThis as any).createImageBitmap = previous;
  }
}));

test('224-byte UV1 material routes decoded textures into the expected bindings and transfers its owner', async () => withUsage(async () => {
  const { primitive, materials } = await fixture();
  const uploaded: any = { view: {}, sampler: {}, destroy() {} };
  const calls: string[] = [];
  const mock = setup(materials, {
    textureDescriptors: [{ textures: { baseColor: { index: 0 }, normal: { index: 1, scale: 0.75 } } }],
    getTexture: async (index: number, colorSpace: string) => { calls.push(index + ':' + colorSpace); return uploaded; },
    normalOcclusionMaterials: new Map([[primitive.materialIndex, {
      normal: { texCoord: 1, transform: { offset: [0, 0], scale: [1, 1], rotation: 0, texCoord: 1 } },
    }]]),
  });
  let disposed = 0, entries: any[] = [], payload: Float32Array | undefined, shader = '';
  const owner: any = { buffer: {}, async createBindGroup(value: any[]) { entries = value; return {}; },
    dispose() { disposed += 1; } };
  const stage = createViewerSceneMaterialStage(mock.options, {
    createNormalOcclusionOwner: (async (_device: any, source: string, data: Float32Array) => {
      shader = source; payload = data; return owner;
    }) as any,
  });
  const material = await stage.getMaterial(primitive);
  assert.deepEqual(calls, ['0:srgb', '1:linear']);
  assert.equal(payload!.byteLength, 224);
  assert.ok(shader.includes('@location(5)'));
  assert.equal(entries.length, 10);
  assert.equal(entries.find(entry => entry.binding === 1).resource, uploaded.view);
  assert.equal(entries.find(entry => entry.binding === 7).resource, uploaded.view);
  assert.equal(material.usesNormalOcclusionUv1, true);
  assert.equal(material.hasNormalMap, true);
  assert.equal(material.normalOcclusionOwner, owner);
  stage.transferOwnership();
  stage.rollback();
  assert.equal(disposed, 0, 'transferred owner remains live for draw resources');
}));

test('224-byte owner is disposed exactly once if bind-group creation fails', async () => withUsage(async () => {
  const { primitive, materials } = await fixture();
  const mock = setup(materials, { normalOcclusionMaterials: new Map([[primitive.materialIndex, {}]]) });
  let disposed = 0, payloadBytes = 0;
  const owner: any = { buffer: {}, createBindGroup: async () => { throw new Error('bind failed'); },
    dispose() { disposed += 1; } };
  const stage = createViewerSceneMaterialStage(mock.options, {
    createNormalOcclusionOwner: (async (_device: any, _shader: string, payload: Float32Array) => {
      payloadBytes = payload.byteLength; return owner;
    }) as any,
  });
  await assert.rejects(stage.getMaterial(primitive), /bind failed/);
  assert.equal(payloadBytes, 224);
  assert.equal(mock.buffers.length, 0, '224-byte owner, not baseline buffer stage, owns the UBO');
  stage.rollback();
  stage.rollback();
  assert.equal(disposed, 1);
}));

test('late 224-byte owner is disposed when request is cancelled during preparation', async () => withUsage(async () => {
  const { primitive, materials } = await fixture();
  const mock = setup(materials, { normalOcclusionMaterials: new Map([[primitive.materialIndex, {}]]) });
  const created = deferred<any>();
  let disposed = 0;
  const owner = { buffer: {}, createBindGroup: async () => ({}), dispose() { disposed += 1; } };
  const stage = createViewerSceneMaterialStage(mock.options, {
    createNormalOcclusionOwner: (() => created.promise) as any,
  });
  const pending = stage.getMaterial(primitive);
  stage.rollback();
  created.resolve(owner);
  await assert.rejects(pending, /cancelled or closed/);
  assert.equal(disposed, 1);
}));

test('cancelled texture preparation cannot allocate a material buffer', async () => withUsage(async () => {
  const { primitive, materials } = await fixture();
  const upload = deferred<any>();
  let current = true;
  const mock = setup(materials, {
    textureDescriptors: [{ textures: { baseColor: { index: 0 } } }],
    getTexture: () => upload.promise, isCurrentRequest: () => current,
  });
  const stage = createViewerSceneMaterialStage(mock.options);
  const pending = stage.getMaterial(primitive);
  current = false;
  upload.resolve(mock.texture);
  await assert.rejects(pending, /cancelled or closed/);
  stage.rollback();
  assert.equal(mock.buffers.length, 0);
  assert.equal(mock.groups.length, 0);
}));
