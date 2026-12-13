import test from 'node:test';
import assert from 'node:assert/strict';
import { ViewerAttributeAwareLodWorkerClient, estimateViewerAttributeAwareLodWorkerReservationBytes } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-worker.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { repackAttributeAwareMultiUvLodSet } from '../src/terra/geometry/attribute-aware-multi-uv-lod.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';

function uv1Input() {
  const source = createAttributeAwareLodFixture(8).input;
  const uv0 = source.attributes.TEXCOORD_0!;
  return { ...source, attributes: { ...source.attributes, TEXCOORD_1: Float32Array.from(uv0, v => v + .25) } };
}
function workerFactory(tamper = false) {
  return () => {
    const worker: any = {
      onmessage: null, onerror: null, onmessageerror: null, terminate() {},
      postMessage(request: any) {
        const attributes = Object.fromEntries(Object.entries(request.attributes).map(([k, v]) => [k, new Float32Array(v as ArrayBuffer)]));
        const prepared = prepareAttributeAwareLods({ positions:new Float32Array(request.positions), indices:new Uint32Array(request.indices), attributes },
          { targetTriangleCounts:request.targetTriangleCounts });
        const repacked = repackAttributeAwareMultiUvLodSet(prepared).map(({ geometry, levelIndex, texcoord1Stream }) =>
          ({ ...geometry, sourceLevelIndex: levelIndex, texcoord1Stream }));
        const result = structuredClone({ type:'result', id:request.id, prepared, repacked });
        if (tamper) result.repacked.at(-1)!.texcoord1Stream[0] += .5;
        queueMicrotask(() => worker.onmessage?.({ data:result }));
      },
    };
    return worker;
  };
}
test('worker preserves and budgets paired UV1 levels and rejects tampering', async () => {
  const input = uv1Input(), original = input.attributes.TEXCOORD_1.slice(), options = { targetTriangleCounts:[60,40] };
  const noUv1 = { ...input, attributes:{ ...input.attributes } };
  delete (noUv1.attributes as { TEXCOORD_1?:Float32Array }).TEXCOORD_1;
  assert.ok(estimateViewerAttributeAwareLodWorkerReservationBytes(input,options) >
    estimateViewerAttributeAwareLodWorkerReservationBytes(noUv1,options));
  let created = 0;
  const rejectMalformed = new ViewerAttributeAwareLodWorkerClient({workerFactory:() => { created++; return workerFactory()(); }});
  await assert.rejects(rejectMalformed.prepare({ ...input, attributes:{ ...input.attributes, TEXCOORD_1:new Float32Array(2) } },options),/TEXCOORD_1/);
  assert.equal(created,0); rejectMalformed.dispose();
  const client = new ViewerAttributeAwareLodWorkerClient({ workerFactory:workerFactory() });
  const result = await client.prepare(input, options);
  assert.ok(result.repacked.length > 1);
  for (let i=0;i<result.repacked.length;i++) {
    assert.deepEqual(result.repacked[i]!.texcoord1Stream, result.prepared.levels[i]!.attributes.TEXCOORD_1);
    assert.equal(result.repacked[i]!.geometryIdentity, result.prepared.levels[i]);
  }
  assert.deepEqual(input.attributes.TEXCOORD_1,original);
  result.release(); assert.equal(client.retainedBytes,0); client.dispose();
  const bad = new ViewerAttributeAwareLodWorkerClient({workerFactory:workerFactory(true)});
  await assert.rejects(bad.prepare(input,options),/TEXCOORD_1 differs/);
  assert.equal(bad.retainedBytes,0); bad.dispose();
});
