import assert from 'node:assert/strict';
import test from 'node:test';
import { encodeViewerFrameGeometry, type ViewerFrameGeometryInput } from '../src/terra/viewer/viewer-frame-geometry.ts';
import type { ViewerPreparedDrawItem } from '../src/terra/viewer/viewer-scene-draw-stage.ts';

function item(name: string, alphaMode = 'OPAQUE', extra: Record<string, unknown> = {}) {
  return { name, instance: { visible: true, modelBindGroup: 'model-' + name },
    material: { alphaMode, materialBindGroup: 'material-' + name },
    geometry: { vertexBuffer: 'v-' + name, indexBuffer: 'i-' + name, indexCount: 3 }, ...extra } as unknown as ViewerPreparedDrawItem & { name: string };
}
function fixture() {
  const events: string[] = [];
  const pass = {
    setBindGroup(index: number, value: string) { events.push('group ' + index + ' ' + value); },
    setPipeline(value: string) { events.push('pipeline ' + value); },
    setVertexBuffer(index: number, value: string) { events.push('vertex ' + index + ' ' + value); },
    setIndexBuffer(value: string) { events.push('index ' + value); },
    drawIndexed(value: number) { events.push('draw ' + value); },
    drawIndexedIndirect(value: string, offset: number) { events.push('indirect ' + value + ' ' + offset); },
  } as unknown as GPURenderPassEncoder;
  const input = {
    pass, drawItems: [], transparentDrawItems: [], sceneGroup: 'base' as unknown as GPUBindGroup,
    pipelineFor: (draw: ReturnType<typeof item>) => ('pipeline-' + draw.name) as unknown as GPURenderPipeline,
    bindGeometry: (_pass: GPURenderPassEncoder, draw: ReturnType<typeof item>) => events.push('geometry ' + draw.name),
    bindSsao: (_pass: GPURenderPassEncoder, draw: ReturnType<typeof item>) => events.push('ssao ' + draw.name),
    drawSkinPnt: (_pass: GPURenderPassEncoder, draw: ReturnType<typeof item>) => events.push('pnt ' + draw.name),
    drawMorphSkin: () => events.push('morph-skin'),
  } satisfies ViewerFrameGeometryInput<ReturnType<typeof item>>;
  return { events, input };
}
test('direct opaque, PNT and sorted transparent draws preserve selected shadow bindings and order', () => {
  const f = fixture();
  const a = item('a'), pnt = item('pnt', 'OPAQUE', { skinningPntDeformer: {} });
  const blended = item('blend', 'BLEND');
  encodeViewerFrameGeometry({ ...f.input, drawItems: [a, pnt, blended], transparentDrawItems: [blended],
    punctualShadow: { sceneGroup: 'shadow-scene', receiverGroup: 'shadow-receiver', pipeline: 'shadow-pipeline' } as never });
  assert.deepEqual(f.events, [
    'group 0 shadow-scene',
    'pipeline shadow-pipeline', 'group 3 shadow-receiver', 'group 1 material-a', 'group 2 model-a', 'ssao a', 'geometry a', 'index i-a', 'draw 3',
    'pipeline shadow-pipeline', 'group 3 shadow-receiver', 'group 1 material-pnt', 'group 2 model-pnt', 'ssao pnt', 'pnt pnt',
    'morph-skin', 'pipeline pipeline-blend', 'group 1 material-blend', 'group 2 model-blend', 'geometry blend', 'index i-blend', 'draw 3',
  ]);
});
test('cluster draws use indirect offsets, then morph and transparent passes', () => {
  const f = fixture(), opaque = item('o'), blend = item('b', 'BLEND');
  const cluster = { draws: [{ drawItem: opaque, indexBuffer: 'cluster-index', cluster: { commandIndex: 3 } },
    { drawItem: blend, indexBuffer: 'ignored', cluster: { commandIndex: 4 } }], culling: { indirectBuffer: 'commands' } } as never;
  encodeViewerFrameGeometry({ ...f.input, cluster, drawItems: [opaque, blend], transparentDrawItems: [blend],
    directionalShadowGroup: 'directional' as unknown as GPUBindGroup });
  assert.ok(f.events.includes('indirect commands 60'));
  assert.ok(f.events.indexOf('morph-skin') < f.events.indexOf('pipeline pipeline-b'));
  assert.equal(f.events.filter(value => value === 'group 3 directional').length, 2);
});
