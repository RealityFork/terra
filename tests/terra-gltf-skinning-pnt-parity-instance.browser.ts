import {
  classifyGltfSkinPntParityCpu,
  createGltfSkinPntParityInstance,
  type TerraGltfSkinPntParitySource,
} from '../src/terra/gltf/animation/gltf-skinning-pnt-parity-instance.ts';

const WIDTH = 32;
const HEIGHT = 32;
const BYTES_PER_ROW = 256;
const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing status element');
const check: (condition: unknown, message: string) => asserts condition = (condition, message) => {
  if (!condition) throw new Error(message);
};

interface DrawCase {
  readonly label: string;
  readonly source: TerraGltfSkinPntParitySource;
  readonly pose: Float32Array<ArrayBuffer>;
  readonly mirroredGeometry: boolean;
  readonly expected: 'ccw' | 'cw' | 'none';
}

function scaleMatrix(x: number, y: number, z: number): Float32Array<ArrayBuffer> {
  return new Float32Array(new Float32Array([
    x, 0, 0, 0,
    0, y, 0, 0,
    0, 0, z, 0,
    0, 0, 0, 1,
  ]).buffer.slice(0));
}
function pose(first: Float32Array, second: Float32Array): Float32Array<ArrayBuffer> {
  const result = new Float32Array(new ArrayBuffer(32 * 4));
  result.set(first, 0);
  result.set(second, 16);
  return result;
}
function uniformSource(joint = 0): TerraGltfSkinPntParitySource {
  return {
    jointCount: 2,
    jointIndices0: new Uint32Array([joint, 0, 0, 0, joint, 0, 0, 0, joint, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
  };
}
function mixedSource(): TerraGltfSkinPntParitySource {
  return {
    jointCount: 2,
    jointIndices0: new Uint32Array([0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]),
  };
}
function singularSource(): TerraGltfSkinPntParitySource {
  return {
    jointCount: 2,
    jointIndices0: new Uint32Array([0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]),
    weights0: new Float32Array([0.5, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0.5, 0.5, 0, 0]),
  };
}
function vertexPositions(mirrored: boolean): Float32Array<ArrayBuffer> {
  const xSign = mirrored ? -1 : 1;
  const result = new Float32Array(new ArrayBuffer(24));
  result.set([-0.7 * xSign, -0.7, 0.7 * xSign, -0.7, 0, 0.7]);
  return result;
}
function assertPixel(bytes: Uint8Array, shouldDraw: boolean, label: string): void {
  const offset = 16 * BYTES_PER_ROW + 16 * 4;
  const pixel = bytes.subarray(offset, offset + 4);
  if (shouldDraw) {
    check(pixel[1]! > 180 && pixel[0]! < 80,
      label + ': expected visible green center pixel, got ' + Array.from(pixel));
  } else {
    check(pixel[0] === 0 && pixel[1] === 0 && pixel[2] === 0,
      label + ': expected clear center pixel, got ' + Array.from(pixel));
  }
}

const shader = `
struct VertexOutput { @builtin(position) position: vec4<f32> };
@vertex fn vertexMain(@location(0) position: vec2<f32>) -> VertexOutput {
  var output: VertexOutput;
  output.position = vec4<f32>(position, 0.5, 1.0);
  return output;
}
@fragment fn fragmentMain() -> @location(0) vec4<f32> {
  return vec4<f32>(0.1, 0.8, 0.2, 1.0);
}
`;

async function run(): Promise<void> {
  status!.textContent = 'Running PNT parity producer → primitive gate raster checks…';
  if (!('gpu' in navigator)) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const owned: GPUBuffer[] = [];
  const instances: Awaited<ReturnType<typeof createGltfSkinPntParityInstance>>[] = [];
  let target: GPUTexture | undefined;
  try {
    const vertexBuffer = device.createBuffer({
      label: 'PNT parity raster positions',
      size: 24,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    owned.push(vertexBuffer);
    const indexBuffer = device.createBuffer({
      label: 'PNT parity raster triangle indices',
      size: 8,
      usage: GPUBufferUsage.INDEX,
      mappedAtCreation: true,
    });
    owned.push(indexBuffer);
    new Uint16Array(indexBuffer.getMappedRange()).set([0, 1, 2]);
    indexBuffer.unmap();
    const pixelReadback = device.createBuffer({
      label: 'PNT parity setup-only pixel readback',
      size: BYTES_PER_ROW * HEIGHT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    owned.push(pixelReadback);
    const argsReadback = device.createBuffer({
      label: 'PNT parity setup-only indirect readback',
      size: 40,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    owned.push(argsReadback);
    target = device.createTexture({
      label: 'PNT parity raster target',
      size: { width: WIDTH, height: HEIGHT },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    const module = device.createShaderModule({ label: 'PNT parity raster WGSL', code: shader });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    check(errors.length === 0, 'raster shader compile error: ' + errors.map((error) => error.message).join('; '));
    const makePipeline = (frontFace: GPUFrontFace): GPURenderPipeline => device.createRenderPipeline({
      label: 'PNT parity ' + frontFace + ' culled pipeline',
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vertexMain',
        buffers: [{
          arrayStride: 8,
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
        }],
      },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', frontFace, cullMode: 'back' },
    });
    const ccwPipeline = makePipeline('ccw');
    const cwPipeline = makePipeline('cw');

    const scenarios: readonly DrawCase[] = [
      {
        label: 'positive',
        source: uniformSource(0),
        pose: pose(scaleMatrix(1, 1, 1), scaleMatrix(1, 1, 1)),
        mirroredGeometry: false,
        expected: 'ccw',
      },
      {
        label: 'negative',
        source: uniformSource(0),
        pose: pose(scaleMatrix(-1, 1, 1), scaleMatrix(1, 1, 1)),
        mirroredGeometry: true,
        expected: 'cw',
      },
      {
        label: 'positive recovery',
        source: uniformSource(0),
        pose: pose(scaleMatrix(1, 1, 1), scaleMatrix(1, 1, 1)),
        mirroredGeometry: false,
        expected: 'ccw',
      },
      {
        label: 'mixed',
        source: mixedSource(),
        pose: pose(scaleMatrix(1, 1, 1), scaleMatrix(-1, 1, 1)),
        mirroredGeometry: false,
        expected: 'none',
      },
      {
        label: 'singular',
        source: singularSource(),
        pose: pose(scaleMatrix(1, 1, 1), scaleMatrix(-1, 1, 1)),
        mirroredGeometry: false,
        expected: 'none',
      },
    ];

    let uniformInstance: Awaited<ReturnType<typeof createGltfSkinPntParityInstance>> | undefined;
    for (const scenario of scenarios) {
      const instance = scenario.label === 'positive' || scenario.label === 'negative' || scenario.label === 'positive recovery'
        ? uniformInstance ?? (uniformInstance = await createGltfSkinPntParityInstance(device, scenario.source, {
          drawArgs: { indexCount: 3 },
        }))
        : await createGltfSkinPntParityInstance(device, scenario.source, { drawArgs: { indexCount: 3 } });
      if (!instances.includes(instance)) instances.push(instance);
      const cpuStates = classifyGltfSkinPntParityCpu(scenario.source, scenario.pose);
      const cpuParity = [cpuStates[0], cpuStates[2], cpuStates[4]];
      const shouldDraw = scenario.expected !== 'none';
      if (shouldDraw) {
        const expectedParity = scenario.expected === 'cw' ? -1 : 1;
        check(cpuParity.every((value) => value === expectedParity),
          scenario.label + ': CPU oracle does not match expected primitive parity');
      } else {
        const mixedSigns = new Set(cpuParity.filter((value) => value !== 0)).size > 1;
        const invalidVertex = cpuParity.some((value, index) => value === 0 || cpuStates[index * 2 + 1] !== 0);
        check(mixedSigns || invalidVertex,
          scenario.label + ': expected CPU oracle to identify mixed/singular vertices');
      }

      device.queue.writeBuffer(vertexBuffer, 0, vertexPositions(scenario.mirroredGeometry));
      const encoder = device.createCommandEncoder({ label: scenario.label + ' integrated PNT parity frame' });
      const frame = instance.beginFrame(scenario.pose, encoder);
      const pass = encoder.beginRenderPass({
        label: scenario.label + ' culling verification',
        colorAttachments: [{
          view: target.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      frame.draw(pass, (renderPass, frontFace) => {
        renderPass.setPipeline(frontFace === 'ccw' ? ccwPipeline : cwPipeline);
        renderPass.setVertexBuffer(0, vertexBuffer);
        renderPass.setIndexBuffer(indexBuffer, 'uint16');
      });
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: target },
        { buffer: pixelReadback, bytesPerRow: BYTES_PER_ROW, rowsPerImage: HEIGHT },
        { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
      );
      encoder.copyBufferToBuffer(instance.indirectArgsBuffer, 0, argsReadback, 0, 40);
      device.queue.submit([encoder.finish()]);
      frame.markSubmitted();

      await Promise.all([
        pixelReadback.mapAsync(GPUMapMode.READ),
        argsReadback.mapAsync(GPUMapMode.READ),
      ]);
      const pixels = new Uint8Array(pixelReadback.getMappedRange().slice(0));
      const args = new Uint32Array(argsReadback.getMappedRange().slice(0));
      const wantCcw = scenario.expected === 'ccw' ? 1 : 0;
      const wantCw = scenario.expected === 'cw' ? 1 : 0;
      check(args[1] === wantCcw && args[6] === wantCw,
        scenario.label + ': current-frame indirect args were stale/wrong: ' + args[1] + '/' + args[6]);
      assertPixel(pixels, shouldDraw, scenario.label);
      pixelReadback.unmap();
      argsReadback.unmap();
    }
    status!.textContent = 'PASS: producer→gate ordering, current-pose parity reset, CCW/CW culling, mixed/singular fail-closed.';
  } finally {
    for (const instance of instances) instance.dispose();
    target?.destroy();
    for (const buffer of owned) {
      try { buffer.destroy(); } catch { /* Best effort fixture cleanup. */ }
    }
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  if (status) status.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
});
