import { parseStaticGLB } from '../../../src/terra/gltf/gltf-static-mesh.ts';
import { createInterleavedGeometry } from '../../../src/terra/viewer/viewer-geometry.ts';

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
const report = (state: 'running' | 'pass' | 'fail', message: string): void => {
  status.dataset.state = state;
  status.textContent = message;
};

const JSON_CHUNK = 0x4e4f534a;
const BIN_CHUNK = 0x004e4942;
const GLB_MAGIC = 0x46546c67;

function makeFixtureGlb(): Uint8Array {
  const positions = new Float32Array([
    -0.95, -0.6, 0, -0.15, -0.6, 0, -0.95, 0.6, 0, -0.15, 0.6, 0,
     0.15, -0.6, 0,  0.95, -0.6, 0,  0.95, 0.6, 0,  0.15, 0.6, 0,
  ]);
  const strip = new Uint16Array([0, 1, 2, 3]);
  const fan = new Uint16Array([4, 5, 6, 7]);
  const bin = new Uint8Array(positions.byteLength + strip.byteLength + fan.byteLength);
  bin.set(new Uint8Array(positions.buffer), 0);
  bin.set(new Uint8Array(strip.buffer), positions.byteLength);
  bin.set(new Uint8Array(fan.buffer), positions.byteLength + strip.byteLength);

  const document = {
    asset: { version: '2.0', generator: 'Terra strip/fan culling fixture' },
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: positions.byteLength, target: 34962 },
      { buffer: 0, byteOffset: positions.byteLength, byteLength: strip.byteLength, target: 34963 },
      { buffer: 0, byteOffset: positions.byteLength + strip.byteLength, byteLength: fan.byteLength, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 8, type: 'VEC3', min: [-0.95, -0.6, 0], max: [0.95, 0.6, 0] },
      { bufferView: 1, componentType: 5123, count: 4, type: 'SCALAR' },
      { bufferView: 2, componentType: 5123, count: 4, type: 'SCALAR' },
    ],
    meshes: [
      { primitives: [{ attributes: { POSITION: 0 }, indices: 1, mode: 5 }] },
      { primitives: [{ attributes: { POSITION: 0 }, indices: 2, mode: 6 }] },
    ],
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = (json.byteLength + 3) & ~3;
  const binLength = (bin.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const header = new DataView(glb.buffer);
  header.setUint32(0, GLB_MAGIC, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, totalLength, true);
  header.setUint32(12, jsonLength, true);
  header.setUint32(16, JSON_CHUNK, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  header.setUint32(binHeader, binLength, true);
  header.setUint32(binHeader + 4, BIN_CHUNK, true);
  glb.set(bin, binHeader + 8);
  return glb;
}

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const device = await adapter.requestDevice();
  const targetCanvas = document.querySelector<HTMLCanvasElement>('#target');
  if (!targetCanvas) throw new Error('Missing render target canvas.');

  const resources: Array<{ destroy(): void }> = [];
  try {
    const imported = parseStaticGLB(makeFixtureGlb());
    assert(imported.primitives.length === 2, 'Expected strip and fan primitives.');
    assert(imported.primitives[0]!.mode === 4 && imported.primitives[1]!.mode === 4,
      'Both source modes must be normalized to triangle-list mode.');
    assert(imported.primitives[0]!.indices.length === 6 && imported.primitives[1]!.indices.length === 6,
      'Each quad must become two triangle-list triangles.');

    const packed = imported.primitives.map((primitive) => createInterleavedGeometry(primitive));
    const expectedIndices = [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]];
    for (let i = 0; i < packed.length; i += 1) {
      assert(packed[i]!.indices.every((value, index) => value === expectedIndices[i]![index]),
        'Production packer must preserve each converted triangle-list draw.');
    }

    const module = device.createShaderModule({ code: `
      struct VertexInput { @location(0) position: vec3<f32> }
      @vertex fn vertexMain(input: VertexInput) -> @builtin(position) vec4<f32> {
        return vec4<f32>(input.position, 1.0);
      }
      @fragment fn fragmentMain() -> @location(0) vec4<f32> {
        return vec4<f32>(0.9, 0.45, 0.1, 1.0);
      }
    ` });
    const compile = await module.getCompilationInfo();
    const errors = compile.messages.filter((entry) => entry.type === 'error');
    assert(errors.length === 0, 'Fixture WGSL compilation failed: ' + errors.map((entry) => entry.message).join(' | '));
    const target = device.createTexture({
      label: 'strip/fan culling target',
      size: [32, 16, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
      label: 'strip/fan readback',
      size: 16 * 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    resources.push(target, readback);

    const readWithFrontFace = async (frontFace: GPUFrontFace): Promise<readonly number[][]> => {
      const pipeline = device.createRenderPipeline({
        label: 'imported triangle mode frontFace=' + frontFace,
        layout: 'auto',
        vertex: {
          module,
          entryPoint: 'vertexMain',
          buffers: [{ arrayStride: 64, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
        },
        fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
        primitive: { topology: 'triangle-list', frontFace, cullMode: 'back' },
      });
      const buffers = packed.map((geometry, index) => {
        const buffer = device.createBuffer({
          label: 'packed imported mode ' + index,
          size: geometry.vertices.byteLength,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
          mappedAtCreation: true,
        });
        new Float32Array(buffer.getMappedRange()).set(geometry.vertices);
        buffer.unmap();
        resources.push(buffer);
        return buffer;
      });
      const encoder = device.createCommandEncoder({ label: 'strip/fan culling readback' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: target.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      for (let i = 0; i < buffers.length; i += 1) {
        pass.setVertexBuffer(0, buffers[i]!);
        pass.draw(packed[i]!.indices.length);
      }
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: target },
        { buffer: readback, bytesPerRow: 256, rowsPerImage: 16 },
        { width: 32, height: 16, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(readback.getMappedRange()).slice();
      readback.unmap();
      const pixel = (x: number, y: number): number[] => {
        const offset = y * 256 + x * 4;
        return Array.from(bytes.subarray(offset, offset + 4));
      };
      return [pixel(8, 8), pixel(24, 8)];
    };

    const ccw = await readWithFrontFace('ccw');
    assert(ccw.every((pixel) => Math.abs(pixel[0]! - 230) <= 2 && Math.abs(pixel[1]! - 115) <= 2 &&
      Math.abs(pixel[2]! - 26) <= 2 && pixel[3] === 255),
      'Both normalized primitives must survive CCW back-face culling within unorm quantization tolerance: ' + JSON.stringify(ccw));
    const cw = await readWithFrontFace('cw');
    assert(cw.every((pixel) => pixel[0] === 0 && pixel[1] === 0 && pixel[2] === 0 && pixel[3] === 255),
      'Opposite front-face convention must cull both converted primitives: ' + JSON.stringify(cw));

    report('pass',
      'PASS — imported TRIANGLE_STRIP and TRIANGLE_FAN both normalize to the viewer triangle-list geometry packer.\n' +
      'CCW culled raster samples: ' + JSON.stringify(ccw) + '\n' +
      'CW back-face-cull samples: ' + JSON.stringify(cw) + '\n' +
      'The GLB is synthetic; this verifies parser→packer→GPU raster winding, not the full viewer or performance.');
  } catch (error) {
    report('fail', 'FAIL — ' + (error instanceof Error ? error.message : String(error)));
  } finally {
    for (const resource of resources) {
      try { resource.destroy(); } catch {}
    }
    device.destroy();
  }
}

void run();
