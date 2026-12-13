import {
  createGltfGpuTangentFrameOrthogonalizer,
  orthogonalizeGltfTangentFrameCpu,
} from '../src/terra/gltf/gltf-tangent-frame.ts';

const statusElement = document.querySelector<HTMLPreElement>('#status');
if (!statusElement) throw new Error('Missing status element');

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function near(actual: number, expected: number, tolerance: number, label: string): void {
  assert(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance,
    label + ': expected ' + expected + ', got ' + actual);
}
async function read(buffer: GPUBuffer, size: number): Promise<ArrayBuffer> {
  await buffer.mapAsync(GPUMapMode.READ);
  const copy = buffer.getMappedRange(0, size).slice(0);
  buffer.unmap();
  return copy;
}

async function run(): Promise<void> {
  const gpu = navigator.gpu;
  if (!gpu) {
    statusElement!.className = 'skip';
    statusElement!.textContent = 'SKIP: WebGPU is unavailable.';
    return;
  }
  const adapter = await gpu.requestAdapter();
  if (!adapter) {
    statusElement!.className = 'skip';
    statusElement!.textContent = 'SKIP: no WebGPU adapter.';
    return;
  }
  const device = await adapter.requestDevice();
  const cases = [
    {
      name: 'ordinary + large finite vectors',
      normals: new Float32Array([
        0, 0, 4, 0,
        3e38, 0, 0, 1,
        0, 0, 3e38, 1,
      ]),
      tangents: new Float32Array([
        1, 0, 3, -1,
        0, 2e38, 1e38, 1,
        2e-20, 0, 2e-20, -1,
      ]),
    },
    {
      name: 'degenerate projection and invalid normal',
      normals: new Float32Array([
        0, 0, 1, 1,
        0, 0, 0, 1,
      ]),
      tangents: new Float32Array([
        0, 0, 5, -1,
        1, 0, 0, 1,
      ]),
    },
  ];
  const owned: GPUBuffer[] = [];
  try {
    for (const fixture of cases) {
      const expected = orthogonalizeGltfTangentFrameCpu(fixture.normals, fixture.tangents);
      const inputNormals = device.createBuffer({
        label: fixture.name + ' normals',
        size: fixture.normals.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const inputTangents = device.createBuffer({
        label: fixture.name + ' tangents',
        size: fixture.tangents.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const outputReadback = device.createBuffer({
        label: fixture.name + ' tangent output readback',
        size: fixture.tangents.byteLength,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const statusReadback = device.createBuffer({
        label: fixture.name + ' status readback',
        size: 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      owned.push(inputNormals, inputTangents, outputReadback, statusReadback);
      device.queue.writeBuffer(inputNormals, 0, fixture.normals);
      device.queue.writeBuffer(inputTangents, 0, fixture.tangents);
      const helper = await createGltfGpuTangentFrameOrthogonalizer(
        device, inputNormals, inputTangents, fixture.normals.length / 4,
      );
      try {
        const encoder = device.createCommandEncoder({ label: fixture.name + ' orthogonalize and readback' });
        helper.encode(encoder);
        encoder.copyBufferToBuffer(helper.tangentsBuffer, 0, outputReadback, 0, fixture.tangents.byteLength);
        helper.copyStatus(encoder, statusReadback);
        device.queue.submit([encoder.finish()]);
        const [outputBytes, statusBytes] = await Promise.all([
          read(outputReadback, fixture.tangents.byteLength),
          read(statusReadback, 4),
        ]);
        const actual = new Float32Array(outputBytes);
        const actualStatus = new Uint32Array(statusBytes)[0]!;
        assert(actualStatus === expected.status,
          fixture.name + ': status expected ' + expected.status + ', got ' + actualStatus);
        for (let i = 0; i < actual.length; i += 1) {
          near(actual[i]!, expected.tangents[i]!, 2e-5, fixture.name + ' output[' + i + ']');
        }
      } finally {
        helper.dispose();
      }
    }
  } finally {
    for (const buffer of owned) buffer.destroy();
    device.destroy();
  }
  statusElement!.className = 'pass';
  statusElement!.textContent = 'PASS: WGSL agrees with the CPU reference on ordinary, large-finite, small-valid and degenerate cases; status bits and handedness match.';
}

void run().catch((error: unknown) => {
  statusElement!.className = 'fail';
  statusElement!.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
});
