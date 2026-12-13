import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import type { GltfTextureTransformDocument } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import type { StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import type { ViewerCsmMaskDepthEncoder, ViewerCsmMaskTextureBinding } from '../src/terra/viewer/lighting/viewer-csm-mask-depth.ts';
import {
  ViewerCsmMaskSceneLifecycle,
  type ViewerCsmMaskSceneSource,
} from '../src/terra/viewer/lighting/viewer-csm-mask-scene-lifecycle.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

async function fixture(): Promise<{ scene: StaticSceneGLB; document: GltfTextureTransformDocument }> {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/terra-test-alpha-mask.glb', import.meta.url)));
  const parsed = parseGLB(bytes);
  const mesh = parseStaticGLB(bytes, {
    sceneHandling: 'external',
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  return {
    scene: { scene: importGltfScene(parsed.json), primitives: mesh.primitives, materials: mesh.materials },
    document: parsed.json as GltfTextureTransformDocument,
  };
}

function sourceFor(
  scene: StaticSceneGLB,
  document: GltfTextureTransformDocument,
  options: {
    dispose?: () => void;
    resolveTexture?: (index: number | null) => ViewerCsmMaskTextureBinding;
  } = {},
): ViewerCsmMaskSceneSource {
  return {
    scene,
    document,
    resolveTexture: options.resolveTexture ?? (() => ({
      view: {} as GPUTextureView,
      sampler: {} as GPUSampler,
    })),
    dispose: options.dispose ?? (() => {}),
  };
}

function fakeDevice(fences: Array<Promise<void>> = []) {
  const lost = deferred<GPUDeviceLostInfo>();
  const submissions: string[] = [];
  const device = {
    lost: lost.promise,
    queue: {
      onSubmittedWorkDone() {
        submissions.push('fence');
        return fences.shift() ?? Promise.resolve();
      },
    },
  } as unknown as GPUDevice;
  return { device, lose: () => lost.resolve({ message: 'test loss', reason: 'unknown' } as GPUDeviceLostInfo), submissions };
}

function fakeEncoder(onDispose: () => void = () => {}, onEncode: () => void = () => {}): ViewerCsmMaskDepthEncoder {
  return {
    vertexCount: 3,
    drawCount: 1,
    encode() { onEncode(); },
    dispose() { onDispose(); },
  };
}

test('selected real MASK scene prepares once, memoizes shared material bindings, and publishes callback only after ready', async () => {
  const { scene, document } = await fixture();
  const gpu = fakeDevice();
  const resolved: (number | null)[] = [];
  let encoded = 0;
  let receivedDepthOptions: { depthBias?: number; depthBiasSlopeScale?: number } | undefined;
  const lifecycle = new ViewerCsmMaskSceneLifecycle({
    device: gpu.device,
    lightMatrixBindGroupLayout: {} as GPUBindGroupLayout,
    depthOptions: { depthBias: 2, depthBiasSlopeScale: 1.5 },
    createEncoder: async (_device, _layout, prepared, resolveTexture, depthOptions) => {
      receivedDepthOptions = depthOptions;
      assert.ok(prepared.draws.length > 0);
      for (const draw of prepared.draws) resolveTexture(draw.textureIndex);
      // Repeated use of the same glTF texture must reuse the exact cached view/sampler.
      if (prepared.draws.length > 1) resolveTexture(prepared.draws[0]!.textureIndex);
      return fakeEncoder(() => {}, () => { encoded += 1; });
    },
  });

  const loaded = sourceFor(scene, document, {
    resolveTexture(index) {
      resolved.push(index);
      return { view: {} as GPUTextureView, sampler: {} as GPUSampler };
    },
  });
  assert.equal(lifecycle.state, 'empty');
  assert.equal(lifecycle.canSubmitCsmFrame, false);
  const committed = await lifecycle.selectScene(async () => loaded);
  assert.equal(committed, true);
  assert.equal(lifecycle.state, 'ready');
  assert.equal(lifecycle.canSubmitCsmFrame, true);
  assert.equal(lifecycle.hasMaskDraws, true);
  assert.deepEqual(receivedDepthOptions, { depthBias: 2, depthBiasSlopeScale: 1.5 });
  assert.ok(lifecycle.encodeAdditionalCasters);
  lifecycle.encodeAdditionalCasters!({} as GPURenderPassEncoder, {} as GPUBindGroup, 0);
  assert.equal(encoded, 1);
  assert.equal(new Set(resolved).size, resolved.length);
  await lifecycle.dispose();
});

test('late selected-scene load is aborted and disposed without replacing the current generation', async () => {
  const { scene, document } = await fixture();
  const gpu = fakeDevice();
  const late = deferred<ViewerCsmMaskSceneSource>();
  let oldSignal: AbortSignal | undefined;
  let staleDisposed = 0;
  let created = 0;
  const lifecycle = new ViewerCsmMaskSceneLifecycle({
    device: gpu.device,
    lightMatrixBindGroupLayout: {} as GPUBindGroupLayout,
    createEncoder: async () => {
      created += 1;
      return fakeEncoder();
    },
  });

  const staleSelection = lifecycle.selectScene(async signal => {
    oldSignal = signal;
    return late.promise;
  });
  const current = await lifecycle.selectScene(async () => sourceFor(scene, document));
  assert.equal(current, true);
  assert.equal(oldSignal?.aborted, true);
  late.resolve(sourceFor(scene, document, { dispose: () => { staleDisposed += 1; } }));
  assert.equal(await staleSelection, false);
  assert.equal(staleDisposed, 1);
  assert.equal(lifecycle.state, 'ready');
  assert.equal(lifecycle.canSubmitCsmFrame, true);
  assert.equal(created, 1);
  await lifecycle.dispose();
});

test('texture resolution failure blocks CSM submission instead of turning MASK into an OPAQUE caster', async () => {
  const { scene, document } = await fixture();
  const gpu = fakeDevice();
  let disposed = 0;
  const lifecycle = new ViewerCsmMaskSceneLifecycle({
    device: gpu.device,
    lightMatrixBindGroupLayout: {} as GPUBindGroupLayout,
    createEncoder: async (_device, _layout, prepared, resolveTexture) => {
      for (const draw of prepared.draws) resolveTexture(draw.textureIndex);
      return fakeEncoder();
    },
  });
  const result = await lifecycle.selectScene(async () => sourceFor(scene, document, {
    resolveTexture(index) {
      if (index !== null) throw new Error('texture cache miss: ' + index);
      return { view: {} as GPUTextureView, sampler: {} as GPUSampler };
    },
    dispose: () => { disposed += 1; },
  }));

  assert.equal(result, false);
  assert.equal(lifecycle.state, 'failed');
  assert.match(String(lifecycle.error), /texture cache miss/);
  assert.equal(lifecycle.canSubmitCsmFrame, false);
  assert.equal(lifecycle.encodeAdditionalCasters, undefined);
  assert.equal(lifecycle.hasMaskDraws, false);
  assert.equal(disposed, 1);
  await lifecycle.dispose();
});

test('replacement retains old texture ownership until queued CSM submissions finish', async () => {
  const { scene, document } = await fixture();
  const fence = deferred<void>();
  const gpu = fakeDevice([fence.promise]);
  let firstDisposed = 0;
  const lifecycle = new ViewerCsmMaskSceneLifecycle({
    device: gpu.device,
    lightMatrixBindGroupLayout: {} as GPUBindGroupLayout,
    createEncoder: async () => fakeEncoder(),
  });

  assert.equal(await lifecycle.selectScene(async () => sourceFor(scene, document, {
    dispose: () => { firstDisposed += 1; },
  })), true);
  const replacement = lifecycle.selectScene(async () => sourceFor(scene, document));
  assert.equal(lifecycle.state, 'loading');
  assert.equal(lifecycle.encodeAdditionalCasters, undefined);
  assert.equal(lifecycle.canSubmitCsmFrame, false);
  assert.equal(await replacement, true);
  assert.equal(firstDisposed, 0);
  fence.resolve();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(firstDisposed, 1);
  assert.equal(lifecycle.canSubmitCsmFrame, true);
  await lifecycle.dispose();
});

test('device loss during async encoder initialization invalidates and disposes late resources', async () => {
  const { scene, document } = await fixture();
  const gpu = fakeDevice();
  const encoderSetup = deferred<ViewerCsmMaskDepthEncoder>();
  const started = deferred<void>();
  let sourceDisposed = 0;
  let encoderDisposed = 0;
  const lifecycle = new ViewerCsmMaskSceneLifecycle({
    device: gpu.device,
    lightMatrixBindGroupLayout: {} as GPUBindGroupLayout,
    createEncoder: async () => {
      started.resolve();
      return encoderSetup.promise;
    },
  });
  const selection = lifecycle.selectScene(async () => sourceFor(scene, document, {
    dispose: () => { sourceDisposed += 1; },
  }));
  await started.promise;
  gpu.lose();
  await Promise.resolve();
  assert.equal(lifecycle.state, 'device-lost');
  assert.equal(lifecycle.canSubmitCsmFrame, false);
  assert.equal(lifecycle.encodeAdditionalCasters, undefined);
  encoderSetup.resolve(fakeEncoder(() => { encoderDisposed += 1; }));
  assert.equal(await selection, false);
  assert.equal(encoderDisposed, 1);
  assert.equal(sourceDisposed, 1);
});

test('dispose invalidates a loader that resolves after disposal and disposes its source', async () => {
  const { scene, document } = await fixture();
  const gpu = fakeDevice();
  const loaded = deferred<ViewerCsmMaskSceneSource>();
  let sourceDisposed = 0;
  const lifecycle = new ViewerCsmMaskSceneLifecycle({
    device: gpu.device,
    lightMatrixBindGroupLayout: {} as GPUBindGroupLayout,
    createEncoder: async () => fakeEncoder(),
  });
  const selection = lifecycle.selectScene(async () => loaded.promise);
  await lifecycle.dispose();
  loaded.resolve(sourceFor(scene, document, { dispose: () => { sourceDisposed += 1; } }));
  assert.equal(await selection, false);
  assert.equal(sourceDisposed, 1);
  assert.equal(lifecycle.state, 'disposed');
  assert.equal(lifecycle.canSubmitCsmFrame, false);
  assert.equal(lifecycle.encodeAdditionalCasters, undefined);
});
