import { createTerraPntPrimitiveParityGate } from '../src/terra/gltf/animation/gltf-skinning-pnt-primitive-parity.ts';

const WIDTH = 32;
const HEIGHT = 32;
const BYTES_PER_ROW = 256;
const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing status element');
const check: (condition: unknown, message: string) => asserts condition = (condition, message) => {
  if (!condition) throw new Error(message);
};

interface RasterCase {
  readonly label: string;
  readonly parity: readonly number[];
  readonly vertexStatus: readonly number[];
  readonly mirroredGeometry: boolean;
  readonly expectedDraw: boolean;
  readonly expectedFrontFace: 'ccw' | 'cw' | null;
}

const cases: readonly RasterCase[] = [
  { label: 'positive CCW', parity: [1, 1, 1], vertexStatus: [0, 0, 0], mirroredGeometry: false, expectedDraw: true, expectedFrontFace: 'ccw' },
  { label: 'negative CW', parity: [-1, -1, -1], vertexStatus: [0, 0, 0], mirroredGeometry: true, expectedDraw: true, expectedFrontFace: 'cw' },
  { label: 'mixed parity', parity: [1, -1, 1], vertexStatus: [0, 0, 0], mirroredGeometry: false, expectedDraw: false, expectedFrontFace: null },
  { label: 'singular vertex', parity: [1, 1, 1], vertexStatus: [0, 1, 0], mirroredGeometry: false, expectedDraw: false, expectedFrontFace: null },
];

const shader = `
struct VertexOutput {
  @builtin(position) position: vec4<f32>,
};
@vertex
fn vertexMain(@location(0) position: vec2<f32>) -> VertexOutput {
  var output: VertexOutput;
  output.position = vec4<f32>(position, 0.5, 1.0);
  return output;
}
@fragment
fn fragmentMain() -> @location(0) vec4<f32> {
  return vec4<f32>(0.1, 0.8, 0.2, 1.0);
}
`;

function packParity(parity: readonly number[], vertexStatus: readonly number[]): Uint8Array<ArrayBuffer> {
  const storage = new ArrayBuffer(parity.length * 8);
  const view = new DataView(storage);
  for (let index = 0; index < parity.length; index += 1) {
    view.setInt32(index * 8, parity[index]!, true);
    view.setUint32(index * 8 + 4, vertexStatus[index]!, true);
  }
  return new Uint8Array(storage);
}

function positions(mirrored: boolean): Float32Array<ArrayBuffer> {
  const x = mirrored ? -1 : 1;
  return new Float32Array(new ArrayBuffer(24)).map((_unused, index) => {
    const vertex = Math.floor(index / 2);
    const component = index % 2;
    const original = [
      -0.7, -0.7,
       0.7, -0.7,
       0.0,  0.7,
    ][vertex * 2 + component]!;
    return component === 0 ? original * x : original;
  });
}

async function run(): Promise<void> {
  status!.textContent = 'Running real indexed raster parity tests…';
  check('gpu' in navigator, 'WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  check(adapter, 'No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const owned: GPUBuffer[] = [];
  let gate: Awaited<ReturnType<typeof createTerraPntPrimitiveParityGate>> | undefined;
  let texture: GPUTexture | undefined;
  try {
    const stateBuffer = device.createBuffer({
      label: 'primitive parity producer state',
      size: 24,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    owned.push(stateBuffer);
    const vertexBuffer = device.createBuffer({
      label: 'mirrored/non-mirrored triangle positions',
      size: 24,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    owned.push(vertexBuffer);
    const indexBuffer = device.createBuffer({
      label: 'triangle indices',
      size: 8,
      usage: GPUBufferUsage.INDEX,
      mappedAtCreation: true,
    });
    owned.push(indexBuffer);
    new Uint16Array(indexBuffer.getMappedRange()).set([0, 1, 2]);
    indexBuffer.unmap();

    const readback = device.createBuffer({
      label: 'setup-only raster pixel readback',
      size: BYTES_PER_ROW * HEIGHT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    owned.push(readback);
    const argsReadback = device.createBuffer({
      label: 'setup-only indirect command readback',
      size: 40,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    owned.push(argsReadback);
    texture = device.createTexture({
      label: 'parity raster target',
      size: { width: WIDTH, height: HEIGHT },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    const module = device.createShaderModule({ label: 'parity raster shader', code: shader });
    const info = await module.getCompilationInfo();
    const shaderErrors = info.messages.filter((message) => message.type === 'error');
    check(shaderErrors.length === 0, 'raster WGSL compilation failed: ' + shaderErrors.map((item) => item.message).join('; '));
    const vertexBuffers: GPUVertexBufferLayout[] = [{
      arrayStride: 8,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
    }];
    const makePipeline = (frontFace: GPUFrontFace): GPURenderPipeline => device.createRenderPipeline({
      label: 'backface-culling ' + frontFace + ' pipeline',
      layout: 'auto',
      vertex: { module, entryPoint: 'vertexMain', buffers: vertexBuffers },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', frontFace, cullMode: 'back' },
    });
    const ccwPipeline = makePipeline('ccw');
    const cwPipeline = makePipeline('cw');
    gate = await createTerraPntPrimitiveParityGate(device, { vertexStateBuffer: stateBuffer }, {
      vertexCount: 3,
      drawArgs: { indexCount: 3 },
    });

    for (const testCase of cases) {
      device.queue.writeBuffer(stateBuffer, 0, packParity(testCase.parity, testCase.vertexStatus));
      device.queue.writeBuffer(vertexBuffer, 0, positions(testCase.mirroredGeometry));
      const encoder = device.createCommandEncoder({ label: testCase.label + ' gated raster' });
      const frame = gate.beginFrame(encoder);
      const renderPass = encoder.beginRenderPass({
        label: testCase.label + ' render',
        colorAttachments: [{
          view: texture.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      frame.draw(renderPass, (pass, frontFace) => {
        pass.setPipeline(frontFace === 'ccw' ? ccwPipeline : cwPipeline);
        pass.setVertexBuffer(0, vertexBuffer);
        pass.setIndexBuffer(indexBuffer, 'uint16');
      });
      renderPass.end();
      encoder.copyTextureToBuffer(
        { texture },
        { buffer: readback, bytesPerRow: BYTES_PER_ROW, rowsPerImage: HEIGHT },
        { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
      );
      encoder.copyBufferToBuffer(gate.indirectArgsBuffer, 0, argsReadback, 0, 40);
      device.queue.submit([encoder.finish()]);
      frame.markSubmitted();

      await Promise.all([
        readback.mapAsync(GPUMapMode.READ),
        argsReadback.mapAsync(GPUMapMode.READ),
      ]);
      const pixels = new Uint8Array(readback.getMappedRange().slice(0));
      const centerOffset = 16 * BYTES_PER_ROW + 16 * 4;
      const center = pixels.subarray(centerOffset, centerOffset + 4);
      const args = new Uint32Array(argsReadback.getMappedRange().slice(0));
      const enabledPositive = args[1] === 1;
      const enabledNegative = args[6] === 1;
      check(enabledPositive === (testCase.expectedFrontFace === 'ccw'),
        testCase.label + ': unexpected CCW indirect instanceCount=' + args[1]);
      check(enabledNegative === (testCase.expectedFrontFace === 'cw'),
        testCase.label + ': unexpected CW indirect instanceCount=' + args[6]);
      check(args[1] + args[6] === (testCase.expectedDraw ? 1 : 0),
        testCase.label + ': gate must enable exactly one or zero commands');
      if (testCase.expectedDraw) {
        check(center[1]! > 180 && center[0]! < 80,
          testCase.label + ': matching front-face pipeline did not rasterize center pixel: ' + Array.from(center));
      } else {
        check(center[0] === 0 && center[1] === 0 && center[2] === 0,
          testCase.label + ': invalid primitive should remain clear, got ' + Array.from(center));
      }
      readback.unmap();
      argsReadback.unmap();
    }
    status!.textContent = 'PASS: CCW and mirrored CW meshes rasterize through their matching pipelines; mixed and singular primitives issue no draw.';
  } finally {
    gate?.dispose();
    texture?.destroy();
    for (const buffer of owned) {
      try { buffer.destroy(); } catch { /* Best effort fixture cleanup. */ }
    }
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  if (status) status.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
});
