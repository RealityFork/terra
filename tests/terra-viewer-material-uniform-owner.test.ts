import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  packTerraViewerNormalOcclusionMaterialPayload,
  createTerraViewerNormalOcclusionMaterialBindGroupLayout,
  createTerraViewerNormalOcclusionMaterialOwner,
  disposeTerraViewerNormalOcclusionMaterialOwners,
  TerraViewerMaterialUniformOwnerError,
} from '../src/terra/viewer/materials/viewer-material-uniform-owner.ts';
import { withTerraViewerNormalOcclusionTextureUv, prepareViewerNormalOcclusionTextureUv, packViewerNormalOcclusionUvRows } from '../src/terra/viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS } from './terra-viewer-pbr-texture-uv-variants.ts';
import { buildViewerNormalOcclusionTextureUvFixtureGlb } from './support/terra/fixtures/viewer-normal-occlusion-texture-uv-fixture.ts';

const shader224 = withTerraViewerNormalOcclusionTextureUv(terraViewerShader);

function mockDevice(options: {
  validationError?: Error;
  memoryError?: Error;
  bindGroupValidationError?: Error;
  bindGroupMemoryError?: Error;
  bindGroupFailure?: Error;
  throwOnPushCall?: number;
} = {}) {
  const scopes: string[] = [];
  const writes: Float32Array[] = [];
  let validationPops = 0;
  let memoryPops = 0;
  let pushCalls = 0;
  let lostResolve!: (value: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { lostResolve = resolve; });
  const buffer = {
    size: 224,
    destroyed: 0,
    destroy() { this.destroyed += 1; },
  };
  const device = {
    lost,
    queue: { writeBuffer(_buffer: GPUBuffer, _offset: number, data: Float32Array) { writes.push(new Float32Array(data)); } },
    pushErrorScope(kind: string) {
      pushCalls += 1;
      if (pushCalls === options.throwOnPushCall) throw new Error('simulated push failure');
      scopes.push(kind);
    },
    popErrorScope() {
      const kind = scopes.pop();
      if (kind === 'validation') {
        validationPops += 1;
        return Promise.resolve(validationPops > 1
          ? options.bindGroupValidationError ?? null
          : options.validationError ?? null);
      }
      if (kind === 'out-of-memory') {
        memoryPops += 1;
        return Promise.resolve(memoryPops > 1 ? options.bindGroupMemoryError ?? null : options.memoryError ?? null);
      }
      return Promise.resolve(null);
    },
    createBindGroupLayout(descriptor: GPUBindGroupLayoutDescriptor) { return { descriptor } as unknown as GPUBindGroupLayout; },
    createBuffer(_descriptor: GPUBufferDescriptor) { return buffer as unknown as GPUBuffer; },
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      if (options.bindGroupFailure) throw options.bindGroupFailure;
      return { descriptor } as unknown as GPUBindGroup;
    },
  } as unknown as GPUDevice;
  return { device, buffer, writes, scopes, lose: () => lostResolve({ message: 'test device loss', reason: 'unknown' }) };
}

function installGpuConstants(): () => void {
  const root = globalThis as typeof globalThis & {
    GPUShaderStage?: { FRAGMENT: number };
    GPUBufferUsage?: { UNIFORM: number; COPY_DST: number };
  };
  const originalStage = root.GPUShaderStage;
  const originalUsage = root.GPUBufferUsage;
  root.GPUShaderStage = { FRAGMENT: 2 };
  root.GPUBufferUsage = { UNIFORM: 0x40, COPY_DST: 0x08 };
  return () => {
    if (originalStage === undefined) delete root.GPUShaderStage;
    else root.GPUShaderStage = originalStage;
    if (originalUsage === undefined) delete root.GPUBufferUsage;
    else root.GPUBufferUsage = originalUsage;
  };
}

test('embedded GLB per-slot normal and occlusion transforms pack into exact 224-byte payload', () => {
  const bytes = buildViewerNormalOcclusionTextureUvFixtureGlb();
  const parsed = parseGLB(bytes);
  assert.ok(parsed.bin, 'fixture must contain embedded image payloads');
  const document = parsed.json;
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const material = (document.materials as Array<Record<string, any>>)[0]!;
  assert.equal(material.normalTexture.texCoord, 1, 'normal core set is UV1 before its KHR override');
  assert.equal(material.normalTexture.extensions.KHR_texture_transform.texCoord, 0);
  assert.equal(material.occlusionTexture.texCoord, 1, 'occlusion core set is UV1 before its KHR override');
  assert.notDeepEqual(
    imported.primitives[0]!.attributes.TEXCOORD_0!.values,
    imported.primitives[0]!.attributes.TEXCOORD_1!.values,
  );
  const transforms = prepareViewerNormalOcclusionTextureUv(document, imported.primitives, {
    enabled: true,
    isStatic: true,
    renderPath: 'direct',
  });
  assert.deepEqual(transforms.get(0)?.normal?.transform.offset, [0.25, -0.5]);
  assert.deepEqual(transforms.get(0)?.occlusion?.transform.offset, [-0.125, 0.375]);
  const rows = packViewerNormalOcclusionUvRows(transforms.get(0)!);
  const base = Float32Array.from({ length: 40 }, (_, index) => index + 0.25);
  const payload = packTerraViewerNormalOcclusionMaterialPayload(base, rows);

  assert.equal(payload.length, 56);
  assert.equal(payload.byteLength, 224);
  assert.deepEqual(payload.slice(0, 40), base);
  assert.deepEqual(payload.slice(40), rows);
  assert.notDeepEqual(payload.slice(40, 48), payload.slice(48, 56));
});

test('material owner creates matching 224-byte layout and complete fixed slot mapping', async () => {
  const restore = installGpuConstants();
  try {
    const mock = mockDevice();
    const initial = new Float32Array(56);
    const sharedLayout = createTerraViewerNormalOcclusionMaterialBindGroupLayout(mock.device);
    const owner = await createTerraViewerNormalOcclusionMaterialOwner(mock.device, shader224, initial, 'test 224 material', sharedLayout);
    assert.equal(owner.layout, sharedLayout);
    assert.equal(owner.abi.byteLength, 224);
    assert.equal(owner.abi.id, 'terra-viewer-material-224-normal-occlusion-uv0-v1');
    assert.equal(mock.writes[0]?.byteLength, 224);
    const layoutEntries = ((owner.layout as unknown as { descriptor: GPUBindGroupLayoutDescriptor }).descriptor.entries);
    assert.equal(layoutEntries[0]?.buffer?.minBindingSize, 224);
    assert.deepEqual(layoutEntries.map(entry => entry.binding), [0,1,2,3,4,5,6,7,8,9,10]);

    const resources = Array.from({ length: 10 }, (_, index) => ({ binding: index + 1, resource: {} })) as GPUBindGroupEntry[];
    const update = Float32Array.from({ length: 56 }, (_, index) => index / 7);
    owner.update(update);
    update[0] = 999;
    assert.equal(mock.writes[1]?.[0], 0, 'queue write uses a private payload snapshot');
    assert.equal(mock.writes[1]?.[55], Math.fround(55 / 7));
    const group = await owner.createBindGroup(resources);
    assert.ok(group);
    assert.deepEqual(mock.scopes, []);
    await assert.rejects(owner.createBindGroup(resources.slice(1)), /exactly ten/);
    await assert.rejects(owner.createBindGroup(resources.map((entry, index) =>
      index === 9 ? { ...entry, binding: 9 } : entry)), /uniquely cover/);
    owner.dispose();
    owner.dispose();
    assert.equal(mock.buffer.destroyed, 1);
    assert.equal(owner.isDisposed, true);
    assert.throws(() => owner.update(initial), /disposed/);
  } finally {
    restore();
  }
});

test('224-byte owner rejects wrong composer and malformed payload before allocating', async () => {
  const restore = installGpuConstants();
  try {
    const mock = mockDevice();
    await assert.rejects(
      createTerraViewerNormalOcclusionMaterialOwner(mock.device, terraViewerShader, new Float32Array(56)),
      /caller expected terra-viewer-material-224/,
    );
    await assert.rejects(
      createTerraViewerNormalOcclusionMaterialOwner(mock.device, shader224, new Float32Array(40)),
      /exactly 56 Float32 values/,
    );
    await assert.rejects(
      createTerraViewerNormalOcclusionMaterialOwner(
        mock.device,
        shader224,
        new Float32Array(56),
        'wrong shared layout',
        {} as GPUBindGroupLayout,
      ),
      /shared layout must be a 224-byte normal\/occlusion layout created for this device/,
    );
    const invalid = new Float32Array(16);
    invalid[15] = Number.NaN;
    assert.throws(() => packTerraViewerNormalOcclusionMaterialPayload(new Float32Array(40), invalid), /finite/);
    assert.deepEqual(mock.writes, []);
  } finally {
    restore();
  }
});

test('deferred resource errors roll back the 224-byte buffer and preserve LIFO scope closure', async () => {
  const restore = installGpuConstants();
  try {
    for (const options of [{ validationError: new Error('layout rejected') }, { memoryError: new Error('oom') }]) {
      const mock = mockDevice(options);
      await assert.rejects(
        createTerraViewerNormalOcclusionMaterialOwner(mock.device, shader224, new Float32Array(56)),
        /resource setup failed/,
      );
      assert.equal(mock.buffer.destroyed, 1);
      assert.deepEqual(mock.scopes, []);
    }
  } finally {
    restore();
  }
});

test('partial error-scope push failure closes earlier scopes and rejects', async () => {
  const restore = installGpuConstants();
  try {
    const mock = mockDevice({ throwOnPushCall: 2 });
    await assert.rejects(
      createTerraViewerNormalOcclusionMaterialOwner(mock.device, shader224, new Float32Array(56)),
      /simulated push failure/,
    );
    assert.deepEqual(mock.scopes, []);
    assert.equal(mock.buffer.destroyed, 0, 'buffer allocation was not reached');
  } finally {
    restore();
  }
});

test('bind-group validation and synchronous failure close scopes and reject', async () => {
  const restore = installGpuConstants();
  try {
    const resources = Array.from({ length: 10 }, (_, index) => ({ binding: index + 1, resource: {} })) as GPUBindGroupEntry[];
    const validationMock = mockDevice({ bindGroupValidationError: new Error('bad texture view') });
    const validationOwner = await createTerraViewerNormalOcclusionMaterialOwner(validationMock.device, shader224, new Float32Array(56));
    await assert.rejects(validationOwner.createBindGroup(resources), /bind-group resource setup failed: bad texture view/);
    assert.deepEqual(validationMock.scopes, []);
    validationOwner.dispose();

    const memoryMock = mockDevice({ bindGroupMemoryError: new Error('bind group oom') });
    const memoryOwner = await createTerraViewerNormalOcclusionMaterialOwner(memoryMock.device, shader224, new Float32Array(56));
    await assert.rejects(memoryOwner.createBindGroup(resources), /bind-group resource setup failed: bind group oom/);
    assert.deepEqual(memoryMock.scopes, []);
    memoryOwner.dispose();

    const syncMock = mockDevice({ bindGroupFailure: new Error('sync bind group failure') });
    const syncOwner = await createTerraViewerNormalOcclusionMaterialOwner(syncMock.device, shader224, new Float32Array(56));
    await assert.rejects(syncOwner.createBindGroup(resources), /sync bind group failure/);
    assert.deepEqual(syncMock.scopes, []);
    syncOwner.dispose();
  } finally {
    restore();
  }
});

test('pending material owner is disposed when bind-group setup fails after allocation', async () => {
  const restore = installGpuConstants();
  try {
    const mock = mockDevice({ bindGroupFailure: new Error('injected bind-group failure') });
    const owner = await createTerraViewerNormalOcclusionMaterialOwner(
      mock.device,
      shader224,
      new Float32Array(56),
    );
    const pendingOwners = new Set([owner]);
    const resources = Array.from({ length: 10 }, (_, index) => ({ binding: index + 1, resource: {} })) as GPUBindGroupEntry[];
    await assert.rejects(owner.createBindGroup(resources), /injected bind-group failure/);
    disposeTerraViewerNormalOcclusionMaterialOwners(pendingOwners);
    assert.equal(pendingOwners.size, 0);
    assert.equal(mock.buffer.destroyed, 1);
  } finally {
    restore();
  }
});

test('device loss invalidates owner updates and destroys the owned buffer once', async () => {
  const restore = installGpuConstants();
  try {
    const mock = mockDevice();
    const owner = await createTerraViewerNormalOcclusionMaterialOwner(mock.device, shader224, new Float32Array(56));
    mock.lose();
    await Promise.resolve();
    await Promise.resolve();
    assert.equal(owner.isDisposed, true);
    assert.throws(() => owner.update(new Float32Array(56)), /device was lost/);
    owner.dispose();
    assert.equal(mock.buffer.destroyed, 1, 'loss and later dispose share one destruction');
  } finally {
    restore();
  }
});

test('production shader variants keep a recognized 224-byte ABI after composition', () => {
  for (const [name, source] of TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS) {
    const composed = withTerraViewerNormalOcclusionTextureUv(source);
    const fields = composed.match(/struct MaterialUniforms \{([\s\S]*?)\n\}/)?.[1];
    assert.ok(fields, name + ' material struct');
    assert.equal((fields!.match(/:\s*vec4<f32>/g) ?? []).length, 14, name + ' has 14 vec4 fields');
    assert.match(fields!, /normalUvRow0:[\s\S]*occlusionUvRow1:/, name + ' has appended normal/occlusion row pairs');
  }
});
