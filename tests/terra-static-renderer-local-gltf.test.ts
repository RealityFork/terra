import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { createWorldGiResourceLedger } from '../src/terra/gi/world/world-gi-resource-ledger.ts';
import { prepareStaticLocalGltf } from '../src/terra/renderer/static/static-renderer-local-gltf.ts';
import { preflightStaticRendererOptions } from '../src/terra/renderer/static/static-renderer-options.ts';
import { createStaticRendererSceneOwner } from '../src/terra/renderer/static/static-renderer-scene-owner.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

const { limits } = preflightStaticRendererOptions({
  maxInputBytes: 16_384, maxSceneCpuBytes: 65_536, maxSceneGpuBytes: 65_536, maxSceneTextureBytes: 65_536,
});
const allowances = {
  documentAllowanceBytes: 16_384, decodeWorkspaceBytes: 16_384,
  rendererAllowanceBytes: 1024, transientAllowanceBytes: 1024,
};

function fixture() {
  const { json, bin } = parseGLB(buildStaticRendererGlb());
  assert.ok(bin);
  json.buffers = [{ uri: 'mesh.bin', byteLength: bin.byteLength }];
  let reads = 0;
  class CountedBlob extends Blob {
    override async arrayBuffer() {
      reads++;
      return super.arrayBuffer();
    }
  }
  const file = new CountedBlob([JSON.stringify(json)]);
  const resources = [{ path: 'mesh.bin', blob: new CountedBlob([new Uint8Array(bin)]) }];
  return { file, resources, reads: () => reads };
}

test('local glTF reserves conversion workspace before reading any Blob', async () => {
  const { file, resources, reads } = fixture();
  const ledger = createWorldGiResourceLedger(file.size + 9 * limits.maxInputBytes - 1);
  const input = prepareStaticLocalGltf(file, resources, {}, {
    limits, accounting: { ledger, allowances }, assertReady() {},
    async loadSceneBytes() { assert.fail('over-budget conversion reached installation'); },
  });
  assert.equal(input.retainedBytes, file.size + resources[0]!.blob.size);
  await assert.rejects(input.load(), /aggregate resource budget/);
  assert.equal(reads(), 0);
  assert.equal(ledger.snapshot().ownerCount, 0);
});

test('loss during conversion releases temporary charges and skips scene publication', async () => {
  const { file, resources, reads } = fixture();
  const ledger = createWorldGiResourceLedger(1024 * 1024);
  const input = prepareStaticLocalGltf(file, resources, {}, {
    limits, accounting: { ledger, allowances },
    assertReady() { if (reads()) throw new Error('injected loss'); },
    async loadSceneBytes() { assert.fail('lost device reached installation'); },
  });
  await assert.rejects(input.load(), /injected loss/);
  assert.equal(reads(), 2);
  assert.equal(ledger.snapshot().totalBytes, 0);
});

test('local paths are captured before queuing and a failed scene retires its admission after the fence', async () => {
  const { file, resources, reads } = fixture();
  const ledger = createWorldGiResourceLedger(1024 * 1024);
  let fenced = false;
  const owner = createStaticRendererSceneOwner(limits.maxPendingInputBytes, async () => {
    assert.ok(ledger.snapshot().phases.candidate > 0, 'work remains charged while the GPU might still reference it');
    fenced = true;
  });
  const input = prepareStaticLocalGltf(file, resources, {}, {
    limits, accounting: { ledger, allowances }, assertReady() {}, sceneIndex: 0,
    async loadSceneBytes({ admission, sceneIndex, bytes, cpuEstimate }) {
      assert.ok(admission);
      assert.equal(sceneIndex, 0);
      assert.ok(cpuEstimate > 0);
      assert.ok(parseGLB(bytes).bin);
      await owner.install(async () => { throw new Error('injected scene failure'); }, () => undefined, admission);
    },
  });
  resources[0]!.path = 'renamed-after-capture.bin';
  assert.equal(reads(), 0);
  await assert.rejects(owner.enqueue(input.load, input.retainedBytes), /injected scene failure/);
  assert.equal(fenced, true);
  assert.equal(ledger.snapshot().ownerCount, 0);
  assert.equal(owner.pendingInputBytes, 0);
  assert.equal(owner.current, undefined);
});
