import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { prepareTerraStaticMorphSkinScene } from '../src/terra/renderer/static/static-renderer-morph-skin-scene.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';

function rebuild(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const encoded = new TextEncoder().encode(JSON.stringify(document));
  const jsonSize = Math.ceil(encoded.length / 4) * 4;
  const binSize = Math.ceil(bin.length / 4) * 4;
  const bytes = new Uint8Array(28 + jsonSize + binSize);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, bytes.length, true);
  view.setUint32(12, jsonSize, true); view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonSize); bytes.set(encoded, 20);
  view.setUint32(20 + jsonSize, binSize, true); view.setUint32(24 + jsonSize, 0x004e4942, true);
  bytes.set(bin, 28 + jsonSize);
  return bytes;
}

const cpuCap = 64 * 1024 * 1024;

test('CPU admission keeps validated normal texture and rejects undersized budgets before GPU allocation', async () => {
  const bytes = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const candidate = prepareTerraStaticMorphSkinScene(bytes, { maxCpuBytes: cpuCap });
  assert.deepEqual(candidate.key, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  assert.equal(candidate.staticScene.scene.meshInstances.length, 1);
  assert.equal(candidate.staticScene.primitives.length, 1);
  assert.equal(candidate.staticScene.materials[0]!.textureInfos?.normal?.index, 0);
  assert.ok(candidate.cpuBytes <= cpuCap && candidate.gpuBytes > 0);
  let allocated = false;
  const factory: any = async () => { allocated = true; throw new Error('unexpected'); };
  await assert.rejects(candidate.createGpu({} as GPUDevice, { maxGpuBytes: candidate.gpuBytes - 1, isCurrent: () => true }, factory), /GPU estimate/);
  assert.equal(allocated, false);
  assert.throws(() => prepareTerraStaticMorphSkinScene(bytes, { maxCpuBytes: 1024 }), /budget/);
});

test('imports skinned meshes with missing tangents and either optional or present normal texture', () => {
  for (const normalMap of [false, true]) {
    const source = parseGLB(buildMorphSkinPntAnimatedGlb({ normalMap }));
    const document = source.json as Record<string, any>;
    delete document.meshes[0].primitives[0].attributes.TANGENT;
    const original = rebuild(document, source.bin!);
    const candidate = prepareTerraStaticMorphSkinScene(original, { maxCpuBytes: cpuCap });
    assert.equal(candidate.primitive.material.textures.normal !== null, normalMap);
    assert.deepEqual([...candidate.primitive.indices], [0, 1, 2]);
    assert.equal(candidate.primitive.tangents?.length, candidate.primitive.vertexCount * 4);
    assert.equal((parseGLB(original).json as typeof document).meshes[0].primitives[0].attributes.TANGENT, undefined);
  }
});

test('pose metadata preflight bounds animation and inverse-bind accessor counts before decoding', () => {
  const source = parseGLB(buildMorphSkinPntAnimatedGlb({ normalMap: true }));
  assert.ok(source.bin);
  const animation = structuredClone(source.json) as Record<string, any>;
  const outputIndex = animation.animations[0].samplers[0].output;
  animation.accessors[outputIndex].count = 1_000_000;
  assert.throws(() => prepareTerraStaticMorphSkinScene(rebuild(animation, source.bin!), { maxCpuBytes: cpuCap }), /estimate/);
  const inverse = structuredClone(source.json) as Record<string, any>;
  inverse.accessors[inverse.skins[0].inverseBindMatrices].count = 1_000_000;
  assert.throws(() => prepareTerraStaticMorphSkinScene(rebuild(inverse, source.bin!), { maxCpuBytes: cpuCap }), /inverse bind estimate/);
});

test('one pose snapshot drives joint data and model matrix; retirement waits for frame and GPU fence', async () => {
  const bytes = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const independent = prepareGltfGpuMorphSkinPntGlb(bytes, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const expectedController = createGltfMorphSkinPntSceneController(bytes, independent);
  expectedController.selectClip(0);
  const expected = expectedController.sample(0.5);
  const expectedWorld = new Float32Array(expectedController.getNode(0)!.worldMatrix);
  const candidate = prepareTerraStaticMorphSkinScene(bytes, { maxCpuBytes: cpuCap });
  bytes.fill(0);
  let resolveFence!: () => void;
  const fence = new Promise<void>(done => { resolveFence = done; });
  const calls: string[] = [];
  let sampledJoints: number[] = [];
  const device: any = { queue: { onSubmittedWorkDone: () => fence } };
  const factory: any = async (_device: unknown, prepared: any) => ({
    targetCount: prepared.morph.targetCount,
    beginFrame(_weights: unknown, matrices: ArrayLike<number>) {
      sampledJoints = Array.from(matrices);
      return { encode() { calls.push('encode'); }, draw(pass: any, setup: any) { calls.push('draw'); setup(pass, {}); },
        commit() { calls.push('commit'); }, cancel() { calls.push('cancel'); } };
    },
    dispose() { calls.push('dispose'); },
  });
  const owner = await candidate.createGpu(device, { maxGpuBytes: candidate.gpuBytes, isCurrent: () => true }, factory);
  assert.ok(owner.clip.duration > 0);
  const finalPose = expectedController.sample(owner.clip.startTime + owner.clip.duration);
  const clamped = owner.beginFrame(1e10, false, () => {});
  assert.deepEqual(sampledJoints, Array.from(finalPose.jointMatrices));
  clamped.cancel();
  calls.length = 0;
  let usedModel: Float32Array | undefined;
  const frame = owner.beginFrame(0.5, false, (_pass, _buffers, model) => { usedModel = model; });
  assert.deepEqual(sampledJoints, Array.from(expected.jointMatrices));
  assert.deepEqual(frame.modelMatrix, expectedWorld);
  frame.encode({} as GPUCommandEncoder);
  frame.draw({} as GPURenderPassEncoder);
  assert.deepEqual(usedModel, expectedWorld);
  const retirement = owner.dispose();
  assert.throws(() => owner.beginFrame(0, false, () => {}), /busy or stale/);
  frame.commit();
  await Promise.resolve();
  assert.deepEqual(calls, ['encode', 'draw', 'commit']);
  resolveFence();
  await retirement;
  assert.deepEqual(calls, ['encode', 'draw', 'commit', 'dispose']);
  expectedController.dispose();
});

test('stale async candidate disposes its deformer before rejecting', async () => {
  const candidate = prepareTerraStaticMorphSkinScene(buildMorphSkinPntAnimatedGlb({ normalMap: true }), { maxCpuBytes: cpuCap });
  let current = true, disposed = false;
  let resolve!: (value: any) => void;
  const pendingGpu = new Promise<any>(done => { resolve = done; });
  const device: any = { queue: { onSubmittedWorkDone: async () => {} } };
  const pending = candidate.createGpu(device, { maxGpuBytes: candidate.gpuBytes, isCurrent: () => current }, (async () => pendingGpu) as any);
  current = false;
  resolve({ dispose() { disposed = true; } });
  await assert.rejects(pending, /stale/);
  assert.equal(disposed, true);
});

test('bounded multi-draw shares geometry and commits independent instance poses in one frame', async () => {
  const source = parseGLB(buildMorphSkinPntAnimatedGlb({ normalMap: true, weightStartTime: 2, transformStartTime: 0 }));
  const document = structuredClone(source.json) as Record<string, any>;
  document.meshes[0].primitives.push(structuredClone(document.meshes[0].primitives[0]));
  document.nodes.push({ mesh: 0, skin: 0, weights: [0, 0], translation: [2, 0, 0] });
  document.scenes[0].nodes.push(2);
  for (const animation of document.animations) {
    const sampler = animation.samplers.length;
    animation.samplers.push({ ...animation.samplers[0], input: animation.samplers[1].input });
    animation.channels.push({ sampler, target: { node: 2, path: 'weights' } });
  }
  const bytes = rebuild(document, source.bin!);
  assert.throws(() => prepareTerraStaticMorphSkinScene(bytes, { maxCpuBytes: cpuCap }), /draw/);
  const candidate = prepareTerraStaticMorphSkinScene(bytes, { maxCpuBytes: cpuCap, maxDraws: 4 });
  assert.equal(candidate.staticScene.primitives.length, 2);
  assert.equal(candidate.staticScene.scene.meshInstances.length, 2);
  assert.equal(new Set(candidate.keys.map(key => JSON.stringify(key))).size, 4);
  let allocationCount = 0;
  const calls: string[] = [];
  const sampledWeights: number[][] = [];
  const factory: any = async (_device: unknown, prepared: any) => {
    const index = allocationCount++;
    return {
      targetCount: prepared.morph.targetCount,
      beginFrame(weights: ArrayLike<number>) {
        sampledWeights[index] = Array.from(weights);
        return {
          encode() { calls.push('encode:' + index); },
          draw(pass: any, setup: any) { setup(pass, {}); },
          commit() { calls.push('commit:' + index); },
          cancel() { calls.push('cancel:' + index); },
        };
      },
      dispose() { calls.push('dispose:' + index); },
    };
  };
  const device: any = { queue: { onSubmittedWorkDone: async () => {} } };
  await assert.rejects(candidate.createGpu(device, { maxGpuBytes: candidate.gpuBytes - 1, isCurrent: () => true }, factory), /GPU estimate/);
  assert.equal(allocationCount, 0);
  const freshCandidate = prepareTerraStaticMorphSkinScene(bytes, { maxCpuBytes: cpuCap, maxDraws: 4 });
  const owner = await freshCandidate.createGpu(device, { maxGpuBytes: freshCandidate.gpuBytes, isCurrent: () => true }, factory);
  const drawn = new Map<number, number[]>();
  assert.deepEqual(owner.clip, { index: 0, startTime: 0, duration: 3 });
  const frame = owner.beginFrame(2.5, false, (_pass, _buffers, matrix, key) => {
    drawn.set(key.nodeIndex, Array.from(matrix));
  });
  assert.equal(frame.modelMatrices.length, 4);
  assert.notDeepEqual(sampledWeights[0], sampledWeights[2]);
  frame.encode({} as GPUCommandEncoder);
  frame.draw({} as GPURenderPassEncoder);
  frame.commit();
  assert.equal(drawn.size, 2);
  assert.equal(drawn.get(2)![12]! - drawn.get(0)![12]!, 2);
  assert.equal(calls.filter(call => call.startsWith('encode:')).length, 4);
  assert.equal(calls.filter(call => call.startsWith('commit:')).length, 4);
  assert.deepEqual(owner.clips.map(clip => clip.index), [0, 1, 2]);
  const beforeSwitch = sampledWeights.map(weights => [...weights]);
  owner.selectClip(1);
  assert.equal(owner.clip.index, 1);
  const otherFrame = owner.beginFrame(0.5, false, () => {});
  assert.notDeepEqual(sampledWeights, beforeSwitch);
  assert.throws(() => owner.selectClip(0), /busy or stale/);
  otherFrame.cancel();
  assert.throws(() => owner.selectClip(99), /out of range/);
  assert.equal(owner.clip.index, 1);
  await owner.dispose();
  assert.equal(calls.filter(call => call.startsWith('dispose:')).length, 4);

  const staleCandidate = prepareTerraStaticMorphSkinScene(bytes, { maxCpuBytes: cpuCap, maxDraws: 4 });
  let current = true;
  let releaseSecond!: (gpu: any) => void;
  let releaseFence!: () => void;
  const second = new Promise<any>(resolve => { releaseSecond = resolve; });
  const fence = new Promise<void>(resolve => { releaseFence = resolve; });
  const retired: number[] = [];
  let created = 0;
  const pending = staleCandidate.createGpu({ queue: { onSubmittedWorkDone: () => fence } } as any,
    { maxGpuBytes: staleCandidate.gpuBytes, isCurrent: () => current },
    (async () => {
      const index = created++;
      if (index === 1) return second;
      return { dispose() { retired.push(index); } };
    }) as any);
  await Promise.resolve();
  current = false;
  releaseSecond({ dispose() { retired.push(1); } });
  await Promise.resolve();
  assert.deepEqual(retired, []);
  releaseFence();
  await assert.rejects(pending, /stale/);
  assert.deepEqual(retired, [0, 1]);
});

test('a failed clip switch restores the previous controller pose and clip', async () => {
  const source = parseGLB(buildMorphSkinPntAnimatedGlb({ normalMap: true }));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  const clip = document.animations[2];
  const scaleChannel = clip.channels.find((channel: any) => channel.target.path === 'scale');
  const accessor = document.accessors[clip.samplers[scaleChannel.sampler].output];
  const view = document.bufferViews[accessor.bufferView];
  const binary = source.bin.slice();
  new DataView(binary.buffer, binary.byteOffset, binary.byteLength)
    .setFloat32((view.byteOffset ?? 0) + (accessor.byteOffset ?? 0) + 8, 0, true);
  const candidate = prepareTerraStaticMorphSkinScene(rebuild(document, binary), { maxCpuBytes: cpuCap });
  let weights: number[] = [];
  const factory: any = async (_device: unknown, prepared: any) => ({
    targetCount: prepared.morph.targetCount,
    beginFrame(value: ArrayLike<number>) {
      weights = Array.from(value);
      return { encode() {}, draw() {}, commit() {}, cancel() {} };
    },
    dispose() {},
  });
  const owner = await candidate.createGpu({ queue: { onSubmittedWorkDone: async () => {} } } as any,
    { maxGpuBytes: candidate.gpuBytes, isCurrent: () => true }, factory);
  owner.selectClip(1);
  const first = owner.beginFrame(0.5, false, () => {});
  const before = { matrix: Array.from(first.modelMatrix), weights: [...weights] };
  first.encode({} as GPUCommandEncoder);
  first.draw({} as GPURenderPassEncoder);
  first.commit();
  assert.throws(() => owner.selectClip(2), /singular|invertible|joint|scale/i);
  assert.equal(owner.clip.index, 1);
  const again = owner.beginFrame(0.5, false, () => {});
  assert.deepEqual(Array.from(again.modelMatrix), before.matrix);
  assert.deepEqual(weights, before.weights);
  again.cancel();
  await owner.dispose();
});

test('TRS-only and partially weighted clips use each mesh instance default morph weights', async () => {
  const source = parseGLB(buildMorphSkinPntAnimatedGlb({ normalMap: true }));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.meshes[0].weights = [0.1, 0.2];
  document.nodes[0].weights = [0.3, 0.4];
  document.nodes.push({ mesh: 0, skin: 0, weights: [0.6, 0.7], translation: [2, 0, 0] });
  document.scenes[0].nodes.push(2);
  for (const animation of document.animations) {
    const weightsChannel = animation.channels.find((channel: any) => channel.target.path === 'weights');
    animation.channels.push({ sampler: weightsChannel.sampler, target: { node: 2, path: 'weights' } });
  }
  document.animations[1].channels = document.animations[1].channels.filter((channel: any) =>
    !(channel.target.path === 'weights' && channel.target.node === 0));
  document.animations[2].channels = document.animations[2].channels.filter((channel: any) => channel.target.path !== 'weights');
  const bytes = rebuild(document, source.bin);
  const candidate = prepareTerraStaticMorphSkinScene(bytes, { maxCpuBytes: cpuCap, maxDraws: 2 });
  const sampled: number[][] = [];
  let index = 0;
  const factory: any = async (_device: unknown, prepared: any) => {
    const draw = index++;
    return { targetCount: prepared.morph.targetCount,
      beginFrame(weights: ArrayLike<number>) {
        sampled[draw] = Array.from(weights);
        return { encode() {}, draw() {}, commit() {}, cancel() {} };
      },
      dispose() {},
    };
  };
  const owner = await candidate.createGpu({ queue: { onSubmittedWorkDone: async () => {} } } as any,
    { maxGpuBytes: candidate.gpuBytes, isCurrent: () => true }, factory);
  owner.selectClip(1);
  const mixed = owner.beginFrame(0.5, false, () => {});
  assert.deepEqual(sampled[0], [Math.fround(0.3), Math.fround(0.4)]);
  assert.notDeepEqual(sampled[1], [Math.fround(0.6), Math.fround(0.7)]);
  mixed.cancel();
  owner.selectClip(2);
  const trsOnly = owner.beginFrame(0, false, () => {});
  assert.deepEqual(sampled[0], [Math.fround(0.3), Math.fround(0.4)]);
  assert.deepEqual(sampled[1], [Math.fround(0.6), Math.fround(0.7)]);
  trsOnly.cancel();
  await owner.dispose();
});

test('bounded draw admission rejects excess selected instances and primitives', () => {
  const source = parseGLB(buildMorphSkinPntAnimatedGlb({ normalMap: true }));
  const instanceDocument = structuredClone(source.json) as Record<string, any>;
  for (let index = 0; index < 16; index++) {
    const nodeIndex = instanceDocument.nodes.length;
    instanceDocument.nodes.push({ mesh: 0, skin: 0, weights: [0, 0] });
    instanceDocument.scenes[0].nodes.push(nodeIndex);
  }
  assert.throws(() => prepareTerraStaticMorphSkinScene(rebuild(instanceDocument, source.bin!), {
    maxCpuBytes: cpuCap, maxDraws: 16,
  }), /selected draw count/);

  const primitiveDocument = structuredClone(source.json) as Record<string, any>;
  for (let index = 0; index < 16; index++) {
    primitiveDocument.meshes[0].primitives.push(structuredClone(primitiveDocument.meshes[0].primitives[0]));
  }
  assert.throws(() => prepareTerraStaticMorphSkinScene(rebuild(primitiveDocument, source.bin!), {
    maxCpuBytes: cpuCap, maxDraws: 16,
  }), /selected draw count/);
});
