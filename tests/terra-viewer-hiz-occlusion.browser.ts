import { buildViewerHiZDepthPyramid, createViewerHiZPyramid } from '../src/terra/viewer/geometry/viewer-hiz-pyramid.ts';
import {
  createViewerHiZOcclusionPass,
  evaluateViewerHiZOcclusion,
  type ViewerHiZScreenBounds,
} from '../src/terra/viewer/geometry/viewer-hiz-occlusion.ts';

const DEPTH_SHADER = /* wgsl */`
@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  var positions = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f(3.0, -1.0),
    vec2f(-1.0, 3.0),
  );
  return vec4f(positions[index], 0.5, 1.0);
}

@fragment
fn fs() -> @builtin(frag_depth) f32 {
  return 0.25;
}
`;

const candidates: readonly ViewerHiZScreenBounds[] = [
  { minX: 0, minY: 0, maxX: 2, maxY: 2, nearestDepth: 0.8 },
  { minX: 2, minY: 0, maxX: 4, maxY: 2, nearestDepth: 0.1 },
  { minX: 0, minY: 2, maxX: 2, maxY: 4, nearestDepth: 0.8, crossesNearPlane: true },
  { minX: 7, minY: 0, maxX: 9, maxY: 2, nearestDepth: 0.8 },
  { minX: 4, minY: 0, maxX: 6, maxY: 2, nearestDepth: 0.2500005 },
  { minX: 4, minY: 2, maxX: 8, maxY: 4, nearestDepth: 0.251 },
];

async function readResults(device: GPUDevice, resultBuffer: GPUBuffer, byteLength: number): Promise<Uint32Array> {
  const staging = device.createBuffer({
    label: 'Hi-Z occlusion browser readback',
    size: byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'Hi-Z occlusion readback encoder' });
    encoder.copyBufferToBuffer(resultBuffer, 0, staging, 0, byteLength);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    return new Uint32Array(staging.getMappedRange().slice(0));
  } finally {
    try { staging.unmap(); } catch { /* Mapping may have failed after device loss. */ }
    staging.destroy();
  }
}

export async function runViewerHiZOcclusionBrowserFixture(
  device: GPUDevice,
  resultElement: HTMLElement,
): Promise<void> {
  const width = 8;
  const height = 4;
  const depthTexture = device.createTexture({
    label: 'Hi-Z occlusion known forward-Z depth fixture',
    size: { width, height },
    format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  let pyramid: Awaited<ReturnType<typeof createViewerHiZPyramid>> | undefined;
  let occlusion: Awaited<ReturnType<typeof createViewerHiZOcclusionPass>> | undefined;
  try {
    const shader = device.createShaderModule({ label: 'Hi-Z occlusion depth fixture WGSL', code: DEPTH_SHADER });
    const pipeline = device.createRenderPipeline({
      label: 'Hi-Z occlusion constant-depth fixture',
      layout: 'auto',
      vertex: { module: shader, entryPoint: 'vs' },
      fragment: { module: shader, entryPoint: 'fs', targets: [] },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
    });

    pyramid = await createViewerHiZPyramid(device, width, height, depthTexture.createView());
    occlusion = await createViewerHiZOcclusionPass(device, pyramid, candidates, { depthBias: 0 });
    const encoder = device.createCommandEncoder({ label: 'Hi-Z occlusion depth, pyramid and predicate' });
    const renderPass = encoder.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: depthTexture.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    renderPass.setPipeline(pipeline);
    renderPass.draw(3);
    renderPass.end();
    pyramid.encode(encoder);
    occlusion.encode(encoder, candidates);
    device.queue.submit([encoder.finish()]);

    const actual = await readResults(device, occlusion.resultBuffer, occlusion.resultByteLength);
    const cpuDepth = new Float32Array(width * height).fill(Math.fround(0.25));
    const oracle = evaluateViewerHiZOcclusion(
      width, height, buildViewerHiZDepthPyramid(width, height, cpuDepth), candidates, { depthBias: 0 },
    );
    const expected = oracle.map((value) => value.visible ? 0 : 1);
    if (actual.length !== expected.length ||
        actual.some((value, index) => value !== expected[index])) {
      throw new Error(`GPU result [${[...actual]}] differs from CPU oracle [${expected}]`);
    }
    if (actual[0] !== 1 || actual[1] !== 0 || actual[2] !== 0 || actual[3] !== 0 ||
        actual[4] !== 0 || actual[5] !== 1) {
      throw new Error(`known occluded/visible/near/outside/boundary cases unexpected: [${[...actual]}]`);
    }
    resultElement.dataset.state = 'pass';
    resultElement.textContent =
      'PASS: GPU cluster predicate matches CPU oracle: occluded, visible, near-plane fail-open, ' +
      'viewport fail-open, depth-margin visible, and separated occluded cases.\n' +
      `Results (0 visible, 1 occluded): [${[...actual].join(', ')}].\n` +
      'This validates a standalone predicate only; no cluster projection, temporal test, compaction, viewer integration, or performance claim.';
  } catch (error) {
    resultElement.dataset.state = 'fail';
    resultElement.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    throw error;
  } finally {
    occlusion?.dispose();
    pyramid?.dispose();
    try { depthTexture.destroy(); } catch { /* Ignore cleanup after device loss. */ }
  }
}
