import assert from 'node:assert/strict';
import test from 'node:test';
import { encodeViewerCsmReceiverFrame, createViewerMorphSkinCsmFrameItems } from '../src/terra/viewer/lighting/viewer-csm-receiver-frame.ts';
import type { ViewerPreparedDrawItem } from '../src/terra/viewer/viewer-scene-draw-stage.ts';
import type { ViewerCsmFramePlan } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';

const identity = [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
function item(name: string, alphaMode: string, extras: Record<string, unknown> = {}) {
  return { name, instance: { visible: true, modelBindGroup: 'model', node: { worldMatrix: identity } },
    material: { alphaMode, materialBindGroup: 'material' },
    geometry: { vertexBuffer: 'vertex', indexBuffer: 'index', indexCount: 3 }, ...extras } as unknown as ViewerPreparedDrawItem & { name: string };
}
test('CSM receiver binds opaque shadows while MASK and BLEND retain direct path', () => {
  const events: string[] = [];
  const pass = { setPipeline: (p: string) => events.push('pipeline ' + p),
    setBindGroup: (i: number, g: string) => events.push('group ' + i + ' ' + g),
    setVertexBuffer() {}, setIndexBuffer() {}, drawIndexed() { events.push('draw'); }, end() { events.push('end'); } };
  const encoder = { beginRenderPass() { events.push('begin'); return pass; } } as unknown as GPUCommandEncoder;
  const device = { queue: { writeBuffer() { events.push('uniform'); } } } as unknown as GPUDevice;
  const texture = { createView() { return {}; } } as unknown as GPUTexture;
  const plan = { farDepths: [1, 2, 3], fits: identity && [1, 2, 3].map(() => ({ lightViewProjection: identity })),
    receiverBindGroup: 'receiver' } as unknown as ViewerCsmFramePlan;
  const opaque = item('opaque', 'OPAQUE'), mask = item('mask', 'MASK'), blend = item('blend', 'BLEND');
  encodeViewerCsmReceiverFrame({ device, encoder, plan, drawItems: [opaque, mask, blend], transparentDrawItems: [blend],
    hdrColorTexture: texture, depthTexture: texture, clearColor: {}, csmSceneBindGroup: 'csm', sceneBindGroup: 'direct',
    csmUniformBuffer: {} as GPUBuffer, view: identity, pipelineFor: draw => draw.name as unknown as GPURenderPipeline,
    bindGeometry() {}, encodePostprocess() { events.push('post'); return true; },
  } as never);
  assert.equal(events[0], 'uniform');
  assert.deepEqual(events.filter(value => value.startsWith('group 0')), ['group 0 csm', 'group 0 direct', 'group 0 direct']);
  assert.equal(events.filter(value => value === 'group 3 receiver').length, 1);
  assert.equal(events.filter(value => value === 'draw').length, 3);
  assert.deepEqual(events.slice(-2), ['end', 'post']);
});
test('morph CSM caster requires live matrix and pipeline before draw state', () => {
  const draw = item('morph', 'OPAQUE', { morphSkinPntInstance: {}, morphSkinPntController: {},
    morphSkinPntPlan: { key: { meshIndex: 1, primitiveIndex: 2, nodeIndex: 3 } } });
  const slot = { current: undefined as GPUBindGroup | undefined };
  const entries = createViewerMorphSkinCsmFrameItems({ drawItems: [draw], receiverBindGroup: {} as GPUBindGroup,
    cascadeMatrixBindGroup: slot, crossfadeEnabled: false, casterPipeline: () => undefined,
    receiverPipeline: () => undefined, receiverSceneBindGroup: () => undefined });
  assert.equal(entries[0]!.key, '1/2/3');
  assert.throws(() => entries[0]!.setupShadowDrawState({} as never, {} as never), /unavailable/);
  assert.throws(() => entries[0]!.setupColorDrawState({} as never, {} as never), /unavailable/);
});
