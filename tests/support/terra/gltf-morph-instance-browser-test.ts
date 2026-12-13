import { morphVertexAttributesCpu } from '../../../src/terra/gltf/animation/gltf-morph-cpu.ts';
import { prepareMorphDemoFixture } from './fixtures/gltf-morph-demo.ts';
import { createGltfGpuMorphInstance, type GltfGpuMorphInstance } from '../../../src/terra/gltf/animation/gltf-morph-instance.ts';

interface ReadbackPair {
  readonly positions: GPUBuffer;
  readonly normals: GPUBuffer;
}

function requireElement<T extends Element>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (element === null) throw new Error('Missing element ' + selector);
  return element;
}

function comparePackedOutput(
  label: string,
  positionsReadback: GPUBuffer,
  normalsReadback: GPUBuffer,
  expectedPositions: Float32Array,
  expectedNormals: Float32Array,
  vertexCount: number,
): { positionError: number; normalError: number } {
  const gpuPositions = new Float32Array(positionsReadback.getMappedRange());
  const gpuNormals = new Float32Array(normalsReadback.getMappedRange());
  let positionError = 0;
  let normalError = 0;
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const source = vertex * 3;
    const packed = vertex * 4;
    for (let axis = 0; axis < 3; axis += 1) {
      positionError = Math.max(positionError, Math.abs(gpuPositions[packed + axis]! - expectedPositions[source + axis]!));
      normalError = Math.max(normalError, Math.abs(gpuNormals[packed + axis]! - expectedNormals[source + axis]!));
    }
    if (gpuPositions[packed + 3] !== 1 || gpuNormals[packed + 3] !== 0) {
      throw new Error(label + ' output vec4 w lanes were incorrect');
    }
  }
  positionsReadback.unmap();
  normalsReadback.unmap();
  const tolerance = 2e-5;
  if (positionError > tolerance || normalError > tolerance) {
    throw new Error(label + ' CPU/GPU delta exceeded tolerance: positions=' +
      positionError + ', normals=' + normalError + ', tolerance=' + tolerance);
  }
  return { positionError, normalError };
}

/**
 * Real-browser GPU fixture for the instance helper. The only buffer readback is
 * test setup: each frame copies its outputs into dedicated staging buffers before
 * the next frame reuses the instance output buffers.
 */
export async function runGltfMorphInstanceGpuBrowserTest(): Promise<void> {
  const status = requireElement<HTMLElement>('#status');
  const output = requireElement<HTMLElement>('#result');
  let device: GPUDevice | undefined;
  let instance: GltfGpuMorphInstance | undefined;
  const staging: GPUBuffer[] = [];
  try {
    if (!navigator.gpu) {
      status.textContent = 'SKIP: WebGPU is unavailable in this browser.';
      status.dataset.state = 'skip';
      return;
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (adapter === null) {
      status.textContent = 'SKIP: no WebGPU adapter is available.';
      status.dataset.state = 'skip';
      return;
    }
    device = await adapter.requestDevice();
    const fixture = prepareMorphDemoFixture();
    instance = await createGltfGpuMorphInstance(device, fixture.preparedPrimitive);
    const vertexCount = instance.vertexCount;
    const byteSize = vertexCount * 16;
    const makeReadbackPair = (label: string): ReadbackPair => {
      const positions = device!.createBuffer({
        label: label + ' positions setup readback',
        size: byteSize,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const normals = device!.createBuffer({
        label: label + ' normals setup readback',
        size: byteSize,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      staging.push(positions, normals);
      return { positions, normals };
    };
    const frameAReadback = makeReadbackPair('frame A');
    const frameBReadback = makeReadbackPair('frame B');
    const copyToReadback = (readback: ReadbackPair) => (
      encoder: GPUCommandEncoder,
      buffers: GltfGpuMorphInstance['drawBuffers'],
    ): void => {
      encoder.copyBufferToBuffer(buffers.positions, 0, readback.positions, 0, byteSize);
      encoder.copyBufferToBuffer(buffers.normals, 0, readback.normals, 0, byteSize);
    };
    const frameAWeights = new Float32Array([0.7, -0.35]);
    const frameBWeights = new Float32Array([-0.25, 0.9]);
    const submittedFrames: string[] = [];
    instance.submitFrame(frameAWeights, (encoder, buffers) => {
      submittedFrames.push('A');
      copyToReadback(frameAReadback)(encoder, buffers);
    });
    instance.submitFrame(frameBWeights, (encoder, buffers) => {
      submittedFrames.push('B');
      copyToReadback(frameBReadback)(encoder, buffers);
    });
    if (submittedFrames.join(',') !== 'A,B') throw new Error('frame submission callback order was incorrect');

    const expectedA = morphVertexAttributesCpu(
      fixture.document,
      [fixture.binary],
      {
        position: 0,
        normal: 1,
        targets: [{ position: 3, normal: 4 }, { position: 5, normal: 6 }],
      },
      frameAWeights,
    );
    const expectedB = morphVertexAttributesCpu(
      fixture.document,
      [fixture.binary],
      {
        position: 0,
        normal: 1,
        targets: [{ position: 3, normal: 4 }, { position: 5, normal: 6 }],
      },
      frameBWeights,
    );
    if (expectedA.normals === undefined || expectedB.normals === undefined) {
      throw new Error('CPU oracle did not produce normals');
    }

    await device.queue.onSubmittedWorkDone();
    await Promise.all([
      frameAReadback.positions.mapAsync(GPUMapMode.READ),
      frameAReadback.normals.mapAsync(GPUMapMode.READ),
      frameBReadback.positions.mapAsync(GPUMapMode.READ),
      frameBReadback.normals.mapAsync(GPUMapMode.READ),
    ]);
    const resultA = comparePackedOutput(
      'frame A', frameAReadback.positions, frameAReadback.normals,
      expectedA.positions, expectedA.normals, vertexCount,
    );
    const resultB = comparePackedOutput(
      'frame B', frameBReadback.positions, frameBReadback.normals,
      expectedB.positions, expectedB.normals, vertexCount,
    );
    let poseDifference = 0;
    for (let component = 0; component < expectedA.positions.length; component += 1) {
      poseDifference = Math.max(poseDifference, Math.abs(expectedA.positions[component]! - expectedB.positions[component]!));
    }
    if (!(poseDifference > 1e-3)) throw new Error('two test weight sets did not produce visibly distinct positions');

    instance.dispose();
    instance.dispose();
    let disposedRejected = false;
    try {
      instance.submitFrame(frameAWeights);
    } catch (error) {
      disposedRejected = error instanceof Error && /disposed/.test(error.message);
    }
    if (!disposedRejected) throw new Error('instance accepted a frame after dispose');

    status.textContent = 'PASS: real WebGPU instance morph compute and ordered output copies';
    status.dataset.state = 'pass';
    output.textContent = [
      'Two different weight sets completed in queue order.',
      'Frame A weights: [' + Array.from(frameAWeights).join(', ') + ']',
      'Frame B weights: [' + Array.from(frameBWeights).join(', ') + ']',
      'Frame A max CPU/GPU position error: ' + resultA.positionError.toExponential(3),
      'Frame A max CPU/GPU normal error: ' + resultA.normalError.toExponential(3),
      'Frame B max CPU/GPU position error: ' + resultB.positionError.toExponential(3),
      'Frame B max CPU/GPU normal error: ' + resultB.normalError.toExponential(3),
      'CPU pose separation: ' + poseDifference.toExponential(3),
      'Setup-only output readbacks: 4 buffers · per-frame runtime readback: none',
      'Instance disposed twice; subsequent frame was rejected.',
    ].join('\n');
  } catch (error) {
    status.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error));
    status.dataset.state = 'fail';
    output.textContent = '';
    console.error(error);
  } finally {
    instance?.dispose();
    for (const buffer of staging) buffer.destroy();
    device?.destroy();
  }
}
