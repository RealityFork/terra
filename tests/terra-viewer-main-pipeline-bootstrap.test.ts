import { test } from 'node:test';
import assert from 'node:assert/strict';
import { bootstrapViewerMainPipelines } from '../src/terra/viewer/viewer-main-pipeline-bootstrap.ts';

function fixture() {
  let current = true, count = 0;
  const events: string[] = [];
  const factory = {
    createPipeline: async () => ({ id: ++count }),
    createViewerPbrUv1PipelineVariants: async () => { throw Error('uv1 unavailable'); },
    createViewerNormalOcclusionPipelineVariants: async () => ({ direct: [], directUv1: [] }),
    createViewerUnlitPipelineVariants: async () => ({}),
  };
  const input = {
    device: {}, format: 'rgba16float', factory, specularAvailable: true, isCurrent: () => current,
    setBase: (p: any[]) => events.push('base:' + p.length),
    setPbrUv1: (p: unknown, e: Error) => events.push(p ? 'uv1' : e.message),
    setNormalOcclusion: () => events.push('normal'),
    setSpecular: () => events.push('specular'),
    setDirectionalShadow: () => events.push('shadow'),
  };
  return { input, factory, events, setCurrent: (v: boolean) => { current = v; } };
}
test('optional pipeline failure retains mandatory rendering and initializes subsequent paths', async () => {
  const f = fixture();
  assert.equal(await bootstrapViewerMainPipelines(f.input as any), true);
  assert.deepEqual(f.events, ['base:4', 'uv1 unavailable', 'normal', 'specular', 'shadow']);
});
test('device loss while required pipeline compilation is pending suppresses publication', async () => {
  const f = fixture();
  let resume!: (value: any) => void;
  f.factory.createPipeline = () => new Promise(resolve => { resume = resolve; });
  const pending = bootstrapViewerMainPipelines(f.input as any);
  f.setCurrent(false);
  resume({});
  // Subsequent required builds still finish, but no state is committed.
  await Promise.resolve();
  resume({});
  await Promise.resolve();
  resume({});
  await Promise.resolve();
  resume({});
  assert.equal(await pending, false);
  assert.deepEqual(f.events, []);
});
