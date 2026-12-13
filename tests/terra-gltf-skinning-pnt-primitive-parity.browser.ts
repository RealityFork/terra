import {
  classifyTerraPntPrimitiveParity,
  createTerraPntPrimitiveParityGate,
  type TerraPntVertexParity,
} from '../src/terra/gltf/animation/gltf-skinning-pnt-primitive-parity.ts';

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing status element');
const check: (condition: unknown, message: string) => asserts condition = (condition, message) => {
  if (!condition) throw new Error(message);
};

interface Case {
  readonly label: string;
  readonly vertices: readonly TerraPntVertexParity[];
}
const cases: readonly Case[] = [
  { label: 'uniform positive', vertices: [{ parity: 1, status: 0 }, { parity: 1, status: 0 }, { parity: 1, status: 0 }] },
  { label: 'uniform negative', vertices: [{ parity: -1, status: 0 }, { parity: -1, status: 0 }, { parity: -1, status: 0 }] },
  { label: 'mixed parity', vertices: [{ parity: 1, status: 0 }, { parity: -1, status: 0 }, { parity: 1, status: 0 }] },
  { label: 'singular vertex', vertices: [{ parity: 1, status: 0 }, { parity: 0, status: 1 }, { parity: 1, status: 0 }] },
  { label: 'unknown parity', vertices: [{ parity: 1, status: 0 }, { parity: 0, status: 0 }, { parity: 1, status: 0 }] },
];

function packVertices(vertices: readonly TerraPntVertexParity[]): Uint8Array<ArrayBuffer> {
  const bytes = new ArrayBuffer(vertices.length * 8);
  const view = new DataView(bytes);
  for (let index = 0; index < vertices.length; index += 1) {
    view.setInt32(index * 8, vertices[index]!.parity, true);
    view.setUint32(index * 8 + 4, vertices[index]!.status, true);
  }
  return new Uint8Array(bytes);
}

async function run(): Promise<void> {
  status!.textContent = 'Running primitive-wide GPU parity checks…';
  check('gpu' in navigator, 'WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  check(adapter, 'No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const state = device.createBuffer({
    label: 'test producer vertex parity/status state',
    size: 3 * 8,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const readback = device.createBuffer({
    label: 'test setup-only indirect readback',
    size: 40,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  let gate: Awaited<ReturnType<typeof createTerraPntPrimitiveParityGate>> | undefined;
  try {
    gate = await createTerraPntPrimitiveParityGate(device, { vertexStateBuffer: state }, {
      vertexCount: 3,
      drawArgs: { indexCount: 3, firstIndex: 2, baseVertex: -1 },
    });
    for (const testCase of cases) {
      device.queue.writeBuffer(state, 0, packVertices(testCase.vertices));
      const encoder = device.createCommandEncoder({ label: testCase.label + ' parity reduction' });
      const frame = gate.beginFrame(encoder);
      encoder.copyBufferToBuffer(gate.indirectArgsBuffer, 0, readback, 0, 40);
      device.queue.submit([encoder.finish()]);
      frame.markSubmitted();

      await readback.mapAsync(GPUMapMode.READ);
      const args = new Uint32Array(readback.getMappedRange().slice(0));
      const expected = classifyTerraPntPrimitiveParity(testCase.vertices);
      const positiveInstanceCount = expected.valid && expected.parity === 1 ? 1 : 0;
      const negativeInstanceCount = expected.valid && expected.parity === -1 ? 1 : 0;
      check(args[0] === 3 && args[2] === 2 && args[3] === 0xffff_ffff && args[4] === 0,
        testCase.label + ': positive indirect command metadata mismatch');
      check(args[5] === 3 && args[7] === 2 && args[8] === 0xffff_ffff && args[9] === 0,
        testCase.label + ': negative indirect command metadata mismatch');
      check(args[1] === positiveInstanceCount,
        testCase.label + ': positive/CCW command should have instanceCount=' + positiveInstanceCount + ', got ' + args[1]);
      check(args[6] === negativeInstanceCount,
        testCase.label + ': negative/CW command should have instanceCount=' + negativeInstanceCount + ', got ' + args[6]);
      readback.unmap();
    }
    status!.textContent = 'PASS: only uniform parity enables its matching CCW/CW indirect command; mixed, singular, and unknown vertices suppress both.';
  } finally {
    gate?.dispose();
    readback.destroy();
    state.destroy();
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  if (status) status.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
});
