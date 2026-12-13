import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createPositionOnlyLodFixture,
  createPositionOnlyLodGpuDemo,
  selectFixtureLevel,
} from './terra-viewer-position-lod-gpu.browser.ts';

test('GPU LOD fixture changes selected level with distance and retains source-only fallback', () => {
  const fixture = createPositionOnlyLodFixture();
  assert.equal(fixture.preparation.status, 'prepared');
  const nearCoarse = selectFixtureLevel(fixture, 12, 1e9, 600);
  const farCoarse = selectFixtureLevel(fixture, 180, 1e9, 600);
  const tolerance = Math.sqrt(nearCoarse.screenError * farCoarse.screenError);
  const near = selectFixtureLevel(fixture, 12, tolerance, 600);
  const far = selectFixtureLevel(fixture, 180, tolerance, 600);
  assert.ok(near.triangleCount > far.triangleCount);

  const fallback = createPositionOnlyLodFixture(2, [0]);
  assert.equal(fallback.preparation.status, 'fallback');
  assert.equal(fallback.preparation.reason, 'no-triangle-reduction');
  assert.equal(fallback.preparation.prepared?.levels.length, 1);
  assert.equal(fallback.preparation.prepared?.levels[0]?.indices, fallback.primitive.indices);
});

test('GPU demo preuploads levels once, performs indexed draws, and does no readback', () => {
  const fixture = createPositionOnlyLodFixture();
  assert.equal(fixture.preparation.status, 'prepared');
  const nearCoarse = selectFixtureLevel(fixture, 12, 1e9, 600);
  const farCoarse = selectFixtureLevel(fixture, 180, 1e9, 600);
  const tolerance = Math.sqrt(nearCoarse.screenError * farCoarse.screenError);
  const createdBuffers: { destroy(): void }[] = [];
  const drawCounts: number[] = [];
  let writes = 0;
  let submissions = 0;
  let readbacks = 0;
  const makeBuffer = () => {
    const buffer = { destroy() {} };
    createdBuffers.push(buffer);
    return buffer;
  };
  const device = {
    queue: {
      writeBuffer() { writes += 1; },
      submit() { submissions += 1; },
    },
    createShaderModule() { return {}; },
    createRenderPipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() { return {}; },
    createBuffer() { return makeBuffer(); },
    createTexture() { return { createView() { return {}; }, destroy() {} }; },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            drawIndexed(count: number) { drawCounts.push(count); },
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
    createQuerySet() { readbacks += 1; return {}; },
  };
  const canvas = {
    width: 960,
    height: 600,
  } as HTMLCanvasElement;
  const context = {
    configure() {},
    getCurrentTexture() { return { createView() { return {}; } }; },
  } as unknown as GPUCanvasContext;
  let inputListener: (() => void) | null = null;
  const control = {
    value: '12',
    addEventListener(_type: string, listener: () => void) { inputListener = listener; },
    removeEventListener() { inputListener = null; },
  } as unknown as HTMLInputElement;
  const status = { textContent: '', dataset: {} } as unknown as HTMLElement;
  const controller = createPositionOnlyLodGpuDemo(
    device as unknown as GPUDevice,
    context,
    canvas,
    status,
    control,
    tolerance,
    fixture,
  );
  const uploads = fixture.preparation.prepared!.levels.length * 2 + 1;
  assert.equal(createdBuffers.length, uploads, 'one camera uniform plus one vertex/index pair per level');
  assert.equal(drawCounts.length, 1, 'initial render issues an indexed draw');
  const initialBufferCount = createdBuffers.length;
  control.value = '180';
  inputListener!();
  control.value = '60';
  inputListener!();
  assert.equal(createdBuffers.length, initialBufferCount, 'distance updates allocate no GPU buffers');
  assert.equal(drawCounts.length, 3);
  assert.notEqual(drawCounts[0], drawCounts[1], 'far selection draws a different index count');
  assert.equal(writes, uploads + 2, 'uploads happen once; later writes update only the camera uniform');
  assert.equal(submissions, 3);
  assert.equal(readbacks, 0);
  controller.dispose();
  assert.equal(inputListener, null);
});
