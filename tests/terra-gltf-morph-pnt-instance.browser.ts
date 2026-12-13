import {
  createGltfGpuMorphPntInstance,
} from '../src/terra/gltf/animation/gltf-morph-pnt-instance.ts';
import {
  morphGltfTangentsCpu,
} from '../src/terra/gltf/animation/gltf-morph-tangent.ts';
import type { GltfGpuMorphSource } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';
import type { GltfMorphTangentSource } from '../src/terra/gltf/animation/gltf-morph-tangent.ts';

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function expectedPositions(source: GltfGpuMorphSource, weight: number): Float32Array {
  const out = new Float32Array(source.positions.length);
  const delta = source.targets[0]?.positionDeltas;
  for (let i = 0; i < out.length; i += 1) out[i] = source.positions[i]! + (delta?.[i] ?? 0) * weight;
  return out;
}

function expectedNormals(source: GltfGpuMorphSource, weight: number): Float32Array {
  const out = new Float32Array(source.normals.length);
  const delta = source.targets[0]?.normalDeltas;
  for (let vertex = 0; vertex < out.length / 3; vertex += 1) {
    const base = vertex * 3;
    const x = source.normals[base]! + (delta?.[base] ?? 0) * weight;
    const y = source.normals[base + 1]! + (delta?.[base + 1] ?? 0) * weight;
    const z = source.normals[base + 2]! + (delta?.[base + 2] ?? 0) * weight;
    const length = Math.hypot(x, y, z);
    out[base] = x / length;
    out[base + 1] = y / length;
    out[base + 2] = z / length;
  }
  return out;
}

async function readOutputs(
  device: GPUDevice,
  instance: Awaited<ReturnType<typeof createGltfGpuMorphPntInstance>>,
): Promise<{ positions: Float32Array; normals: Float32Array; tangents: Float32Array }> {
  const readback = device.createBuffer({ size: 144, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder({ label: 'PNT instance setup readback' });
  encoder.copyBufferToBuffer(instance.drawBuffers.positions, 0, readback, 0, 48);
  encoder.copyBufferToBuffer(instance.drawBuffers.normals, 0, readback, 48, 48);
  encoder.copyBufferToBuffer(instance.drawBuffers.tangents, 0, readback, 96, 48);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const bytes = new Uint8Array(readback.getMappedRange().slice(0));
  const result = {
    positions: new Float32Array(bytes.slice(0, 48).buffer),
    normals: new Float32Array(bytes.slice(48, 96).buffer),
    tangents: new Float32Array(bytes.slice(96, 144).buffer),
  };
  readback.unmap();
  readback.destroy();
  return result;
}

function assertArrayNear(actual: Float32Array, expected: Float32Array, label: string): number {
  assert(actual.length === expected.length, label + ' length mismatch');
  let maximum = 0;
  for (let index = 0; index < actual.length; index += 1) {
    const error = Math.abs(actual[index]! - expected[index]!);
    maximum = Math.max(maximum, error);
    assert(error <= 2e-5, label + '[' + index + '] expected ' + expected[index] + ', got ' + actual[index]);
  }
  return maximum;
}

async function run(): Promise<void> {
  const output = document.querySelector<HTMLElement>('#result');
  assert(output, 'Missing #result element');
  if (!navigator.gpu) {
    output.textContent = 'SKIP: WebGPU is unavailable.';
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    output.textContent = 'SKIP: no WebGPU adapter.';
    return;
  }
  const device = await adapter.requestDevice();
  let instance: Awaited<ReturnType<typeof createGltfGpuMorphPntInstance>> | undefined;
  let indexBuffer: GPUBuffer | undefined;
  let target: GPUTexture | undefined;
  try {
    const positionNormalSource: GltfGpuMorphSource = {
      positions: new Float32Array([-0.8, -0.8, 0, 0.8, -0.8, 0, 0, 0.8, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      targets: [{
        positionDeltas: new Float32Array([0.1, 0, 0, 0, 0.1, 0, 0, 0, 0]),
        normalDeltas: new Float32Array([0, 0, 0, 0, 1, 0, 0, 0, 0]),
      }],
    };
    const tangentSource: GltfMorphTangentSource = {
      tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, -1, 0, 1, 0, 1]),
      targets: [new Float32Array([0, 1, 0, 0, 1, 0, -1, 0, 0])],
    };
    instance = await createGltfGpuMorphPntInstance(device, positionNormalSource, tangentSource, {
      drawArgs: { indexCount: 3 },
    });
    indexBuffer = device.createBuffer({ size: 8, usage: GPUBufferUsage.INDEX, mappedAtCreation: true });
    new Uint16Array(indexBuffer.getMappedRange()).set([0, 1, 2]);
    indexBuffer.unmap();
    target = device.createTexture({
      size: { width: 4, height: 4 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const shader = device.createShaderModule({
      code: `
@vertex
fn vs(@location(0) position: vec4<f32>) -> @builtin(position) vec4<f32> {
  return position;
}
@fragment
fn fs() -> @location(0) vec4<f32> {
  return vec4<f32>(0.2, 0.8, 0.3, 1.0);
}
`,
    });
    const pipeline = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
      },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });

    const unpackVec4Xyz = (values: Float32Array): Float32Array => {
      const xyz = new Float32Array(values.length / 4 * 3);
      for (let vertex = 0; vertex < values.length / 4; vertex += 1) {
        xyz[vertex * 3] = values[vertex * 4]!;
        xyz[vertex * 3 + 1] = values[vertex * 4 + 1]!;
        xyz[vertex * 3 + 2] = values[vertex * 4 + 2]!;
      }
      return xyz;
    };
    const deltas: number[] = [];
    for (const weight of [0.5, 1]) {
      instance.submitFrame([weight], {
        colorAttachments: [{
          view: target.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      }, (pass, buffers) => {
        pass.setPipeline(pipeline);
        pass.setVertexBuffer(0, buffers.positions);
        pass.setIndexBuffer(indexBuffer!, 'uint16');
      });
      const gpu = await readOutputs(device, instance);
      const expectedTangent = morphGltfTangentsCpu(tangentSource, [weight]).tangents;
      const positionXyz = unpackVec4Xyz(gpu.positions);
      const normalXyz = unpackVec4Xyz(gpu.normals);
      deltas.push(
        assertArrayNear(positionXyz, expectedPositions(positionNormalSource, weight), 'POSITION@' + weight),
        assertArrayNear(normalXyz, expectedNormals(positionNormalSource, weight), 'NORMAL@' + weight),
        assertArrayNear(gpu.tangents, expectedTangent, 'TANGENT@' + weight),
      );
      for (let vertex = 0; vertex < 3; vertex += 1) {
        assert(gpu.positions[vertex * 4 + 3] === 1, 'POSITION vec4 W must be one');
        assert(gpu.normals[vertex * 4 + 3] === 0, 'NORMAL vec4 W must be zero');
      }
    }
    output.textContent = 'PASS: shared weights 0.5 and 1.0 matched GPU POSITION/NORMAL/TANGENT outputs (max component delta ' +
      Math.max(...deltas).toExponential(3) + '). Fixture-only readback; no viewer integration.';
  } finally {
    instance?.dispose();
    indexBuffer?.destroy();
    target?.destroy();
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  const output = document.querySelector<HTMLElement>('#result');
  if (output) output.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
});
