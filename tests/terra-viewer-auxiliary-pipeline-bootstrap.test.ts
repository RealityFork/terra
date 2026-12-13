import assert from 'node:assert/strict';
import test from 'node:test';
import { bootstrapViewerAuxiliaryPipelines, type ViewerAuxiliaryPipelineBootstrapInput } from '../src/terra/viewer/viewer-auxiliary-pipeline-bootstrap.ts';

function fixture(fail?: (args: unknown[]) => boolean) {
  const calls: unknown[][] = [];
  const publications: string[] = [];
  let current = true;
  const createPipeline = async (...args: unknown[]) => {
    calls.push(args);
    if (fail?.(args)) throw new Error('pipeline failure');
    return { args } as unknown as GPURenderPipeline;
  };
  const input = { device: {} as GPUDevice, format: 'rgba16float' as GPUTextureFormat, createPipeline,
    isCurrent: () => current,
    setSsao: (value: unknown) => publications.push('ssao ' + Boolean(value)),
    setTransparent: (value: unknown) => publications.push('transparent ' + Boolean(value)),
    setSkinning: (value: unknown) => publications.push('skin ' + Boolean(value)),
    setSkinningPnt: (value: unknown) => publications.push('pnt ' + Boolean(value)),
  } as unknown as ViewerAuxiliaryPipelineBootstrapInput;
  return { input, calls, publications, cancel() { current = false; } };
}
test('optional failures retain required transparent and independent skin paths', async () => {
  const f = fixture(args => args[6] === true);
  assert.equal(await bootstrapViewerAuxiliaryPipelines(f.input), true);
  assert.deepEqual(f.publications, ['ssao false', 'transparent true', 'skin true', 'pnt true']);
  assert.equal(f.calls.filter(args => args[4] === true).length, 4);
});
test('required transparency failure propagates and stale candidates are not published', async () => {
  const required = fixture(args => args[4] === true);
  await assert.rejects(bootstrapViewerAuxiliaryPipelines(required.input), /pipeline failure/);
  assert.deepEqual(required.publications, ['ssao true']);
  const stale = fixture();
  const original = stale.input.createPipeline;
  const staleInput = { ...stale.input, createPipeline: (async (...args: Parameters<typeof original>) => {
    const result = await original(...args); stale.cancel(); return result;
  }) as typeof original };
  assert.equal(await bootstrapViewerAuxiliaryPipelines(staleInput), false);
  assert.deepEqual(stale.publications, []);
});
