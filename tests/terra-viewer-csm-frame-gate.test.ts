import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile } from 'node:fs/promises';
import { runViewerCsmFrameGate, type ViewerCsmFrameGateInput } from '../src/terra/viewer/lighting/viewer-csm-frame-gate.ts';

function fixture() {
  const events: string[] = [];
  const input = {
    eligibility: {}, sceneGeneration: 1, previousCsmActive: false, csmRequested: true,
    shadowsRequested: true, directionalReady: true, hizRequested: true, splitPending: false,
    controller: { setEnabled: (value: boolean) => events.push('enable ' + value) }, canSubmit: true,
    resolveBounds: () => { events.push('bounds'); return { status: 'ready', bounds: [] }; },
    setCsmActive: (value: boolean) => events.push('csm ' + value),
    setDirectionalActive: (value: boolean) => events.push('directional ' + value),
    updateDrawModeControls: () => events.push('draw controls'), disableHiZ: () => events.push('disable hiz'),
    setStatus: (value: string) => events.push(value), beforeSubmission: () => events.push('upload'),
    makeSubmission: () => { throw new Error('submit failed'); },
    describeSubmitted: () => 'submitted', rollbackSplit: () => events.push('rollback split'),
    disableFailedCsm: () => events.push('disable failed csm'),
  } as unknown as ViewerCsmFrameGateInput;
  return { input, events };
}
test('viewer disables both static and LOD Hi-Z before CSM early return', async () => {
  const source = await readFile(new URL('./support/terra/viewer/glb-viewer.ts', import.meta.url), 'utf8');
  assert.match(source, /disableHiZ: \(\) => \{\s*viewerHiZGateSnapshot\(\);\s*viewerHiZLodController\.disable\(\);/);
});

test('pending split keeps previous frame and never constructs a submission', () => {
  const f = fixture();
  const result = runViewerCsmFrameGate({ ...f.input, splitPending: true });
  assert.equal(result.mode, 'hold');
  assert.deepEqual(f.events.slice(0, 5), ['bounds', 'csm true', 'enable true', 'draw controls', 'directional false']);
  assert.ok(f.events.includes('disable hiz'));
  assert.ok(!f.events.includes('rollback split'));
});
test('failed CSM submission rolls back split and restores single-map mode in order', () => {
  const f = fixture();
  assert.equal(runViewerCsmFrameGate(f.input).mode, 'continue');
  assert.deepEqual(f.events.slice(-4), ['rollback split', 'csm false', 'disable failed csm', 'directional true']);
});
