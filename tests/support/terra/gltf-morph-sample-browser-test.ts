import { morphVertexAttributesCpu } from '../../../src/terra/gltf/animation/gltf-morph-cpu.ts';
import { prepareMorphDemoFixture } from './fixtures/gltf-morph-demo.ts';
import { createGltfGpuMorphInstance, type GltfGpuMorphInstance } from '../../../src/terra/gltf/animation/gltf-morph-instance.ts';

interface FrameReadback {
  readonly positions: GPUBuffer;
  readonly normals: GPUBuffer;
}

interface ExpectedSample {
  readonly time: number;
  readonly weights: readonly [number, number];
  readonly centerPosition: readonly [number, number, number];
  readonly leftPosition: readonly [number, number, number];
  readonly centerNormal: readonly [number, number, number];
  readonly leftNormal: readonly [number, number, number];
}

const rootThreeDimensionalLength = (x: number, y: number): number => Math.hypot(x, y, 1);
const expectedSamples: readonly ExpectedSample[] = [
  {
    time: 0.5,
    weights: [0.25, 0.625],
    centerPosition: [0, 0.155, 0.0625],
    leftPosition: [-0.8, -0.62, -0.05],
    centerNormal: [0.0375 / rootThreeDimensionalLength(0.0375, 0), 0, 1 / rootThreeDimensionalLength(0.0375, 0)],
    leftNormal: [0, 0.0625 / rootThreeDimensionalLength(0, 0.0625), 1 / rootThreeDimensionalLength(0, 0.0625)],
  },
  {
    time: 1,
    weights: [1, 1],
    centerPosition: [0, 0.62, 0.25],
    leftPosition: [-0.89, -0.62, -0.08],
    centerNormal: [0.15 / rootThreeDimensionalLength(0.15, 0), 0, 1 / rootThreeDimensionalLength(0.15, 0)],
    leftNormal: [0, 0.1 / rootThreeDimensionalLength(0, 0.1), 1 / rootThreeDimensionalLength(0, 0.1)],
  },
  {
    time: 1.5,
    weights: [0.375, 0.85],
    centerPosition: [0, 0.2325, 0.09375],
    leftPosition: [-0.854, -0.62, -0.068],
    centerNormal: [0.05625 / rootThreeDimensionalLength(0.05625, 0), 0, 1 / rootThreeDimensionalLength(0.05625, 0)],
    leftNormal: [0, 0.085 / rootThreeDimensionalLength(0, 0.085), 1 / rootThreeDimensionalLength(0, 0.085)],
  },
];

function requireElement<T extends Element>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (element === null) throw new Error('Missing element ' + selector);
  return element;
}

function assertClose(label: string, actual: number, expected: number, tolerance = 2e-5): number {
  const error = Math.abs(actual - expected);
  if (error > tolerance) {
    throw new Error(label + ': expected ' + expected + ', received ' + actual + ' (delta ' + error + ')');
  }
  return error;
}

export async function runGltfMorphSampleGpuBrowserTest(): Promise<void> {
  const status = requireElement<HTMLElement>('#status');
  const result = requireElement<HTMLElement>('#result');
  let device: GPUDevice | undefined;
  let instance: GltfGpuMorphInstance | undefined;
  const staging: GPUBuffer[] = [];
  try {
    if (!navigator.gpu) {
      status.dataset.state = 'skip';
      status.textContent = 'SKIP: WebGPU is unavailable in this browser.';
      return;
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (adapter === null) {
      status.dataset.state = 'skip';
      status.textContent = 'SKIP: no WebGPU adapter is available.';
      return;
    }
    device = await adapter.requestDevice();
    const response = await fetch('/terra-test-morph-animation.glb');
    if (!response.ok) throw new Error('sample GLB fetch failed with HTTP ' + response.status);
    const bytes = new Uint8Array(await response.arrayBuffer());
    const fixture = prepareMorphDemoFixture(bytes);
    instance = await createGltfGpuMorphInstance(device, fixture.preparedPrimitive);
    const byteSize = instance.vertexCount * 16;
    const readbacks: FrameReadback[] = expectedSamples.map((sample) => {
      const positions = device!.createBuffer({
        label: 'time ' + sample.time + ' positions setup readback',
        size: byteSize,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      staging.push(positions);
      const normals = device!.createBuffer({
        label: 'time ' + sample.time + ' normals setup readback',
        size: byteSize,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      staging.push(normals);
      return { positions, normals };
    });

    const sampledWeights: Float32Array[] = [];
    expectedSamples.forEach((sample, index) => {
      const readback = readbacks[index]!;
      const weights = instance!.submitAnimationFrame(fixture.weightAnimation, sample.time, (encoder, buffers) => {
        encoder.copyBufferToBuffer(buffers.positions, 0, readback.positions, 0, byteSize);
        encoder.copyBufferToBuffer(buffers.normals, 0, readback.normals, 0, byteSize);
      });
      sampledWeights.push(weights);
      assertClose('time ' + sample.time + ' weight[0]', weights[0]!, sample.weights[0], 1e-7);
      assertClose('time ' + sample.time + ' weight[1]', weights[1]!, sample.weights[1], 1e-7);
    });

    const attributes = {
      position: 0,
      normal: 1,
      targets: [{ position: 3, normal: 4 }, { position: 5, normal: 6 }],
    };
    const cpuResults = expectedSamples.map((sample, index) => morphVertexAttributesCpu(
      fixture.document, [fixture.binary], attributes, sampledWeights[index]!,
    ));
    if (cpuResults.some((sample) => sample.normals === undefined)) {
      throw new Error('CPU oracle did not produce normals for all samples');
    }

    await device.queue.onSubmittedWorkDone();
    await Promise.all(readbacks.flatMap((readback) => [
      readback.positions.mapAsync(GPUMapMode.READ),
      readback.normals.mapAsync(GPUMapMode.READ),
    ]));

    let maxCpuPositionError = 0;
    let maxCpuNormalError = 0;
    let maxExplicitSampleError = 0;
    for (let frameIndex = 0; frameIndex < expectedSamples.length; frameIndex += 1) {
      const expected = expectedSamples[frameIndex]!;
      const cpu = cpuResults[frameIndex]!;
      const gpuPositions = new Float32Array(readbacks[frameIndex]!.positions.getMappedRange());
      const gpuNormals = new Float32Array(readbacks[frameIndex]!.normals.getMappedRange());
      for (let vertex = 0; vertex < instance.vertexCount; vertex += 1) {
        const xyz = vertex * 3;
        const xyzw = vertex * 4;
        for (let axis = 0; axis < 3; axis += 1) {
          maxCpuPositionError = Math.max(maxCpuPositionError,
            Math.abs(gpuPositions[xyzw + axis]! - cpu.positions[xyz + axis]!));
          maxCpuNormalError = Math.max(maxCpuNormalError,
            Math.abs(gpuNormals[xyzw + axis]! - cpu.normals![xyz + axis]!));
        }
        if (gpuPositions[xyzw + 3] !== 1 || gpuNormals[xyzw + 3] !== 0) {
          throw new Error('time ' + expected.time + ' had invalid output vec4 w lanes');
        }
      }
      const center = 4 * 4;
      const left = 0;
      for (let axis = 0; axis < 3; axis += 1) {
        maxExplicitSampleError = Math.max(maxExplicitSampleError,
          assertClose('time ' + expected.time + ' center position[' + axis + ']',
            gpuPositions[center + axis]!, expected.centerPosition[axis]!));
        maxExplicitSampleError = Math.max(maxExplicitSampleError,
          assertClose('time ' + expected.time + ' left position[' + axis + ']',
            gpuPositions[left + axis]!, expected.leftPosition[axis]!));
        maxExplicitSampleError = Math.max(maxExplicitSampleError,
          assertClose('time ' + expected.time + ' center normal[' + axis + ']',
            gpuNormals[center + axis]!, expected.centerNormal[axis]!));
        maxExplicitSampleError = Math.max(maxExplicitSampleError,
          assertClose('time ' + expected.time + ' left normal[' + axis + ']',
            gpuNormals[left + axis]!, expected.leftNormal[axis]!));
      }
      readbacks[frameIndex]!.positions.unmap();
      readbacks[frameIndex]!.normals.unmap();
    }

    instance.dispose();
    instance.dispose();
    let disposeRejected = false;
    try {
      instance.submitFrame([0, 0]);
    } catch (error) {
      disposeRejected = error instanceof Error && /disposed/.test(error.message);
    }
    if (!disposeRejected) throw new Error('instance accepted submission after dispose');

    status.dataset.state = 'pass';
    status.textContent = 'PASS: public multi-target GLB → helper → real GPU at t=0.5, 1.0, 1.5';
    result.textContent = [
      'Loaded /terra-test-morph-animation.glb: ' + instance.vertexCount + ' vertices, ' + instance.targetCount + ' targets.',
      'Frames used LINEAR weights samples from the imported GLB animation.',
      'Three distinct times; explicit center and left-column position/normal checks.',
      'Max all-vertex CPU/GPU position delta: ' + maxCpuPositionError.toExponential(3),
      'Max all-vertex CPU/GPU normal delta: ' + maxCpuNormalError.toExponential(3),
      'Max explicit expected-point delta: ' + maxExplicitSampleError.toExponential(3),
      'Setup-only staging readbacks: ' + (readbacks.length * 2) + ' buffers; per-frame readback: none.',
      'Instance dispose was idempotent; a later submission was rejected.',
    ].join('\n');
  } catch (error) {
    status.dataset.state = 'fail';
    status.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error));
    result.textContent = '';
    console.error(error);
  } finally {
    instance?.dispose();
    for (const buffer of staging) buffer.destroy();
    device?.destroy();
  }
}
