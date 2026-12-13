import {
  createGltfGpuSkinningPntParityComposition,
} from '../src/terra/gltf/animation/gltf-skinning-pnt-parity-composition.ts';

const status = document.querySelector<HTMLElement>('#status');
const canvas = document.querySelector<HTMLCanvasElement>('#output');
if (!status || !canvas) throw new Error('PNT parity composition fixture DOM is incomplete');

function report(message: string): void {
  status!.textContent = message;
}

void (async () => {
const gpu = navigator.gpu;
if (!gpu) {
  report('SKIP: WebGPU is unavailable in this browser.');
} else {
  const adapter = await gpu.requestAdapter();
  if (!adapter) {
    report('SKIP: no WebGPU adapter is available.');
  } else {
    const device = await adapter.requestDevice();
    let composition: Awaited<ReturnType<typeof createGltfGpuSkinningPntParityComposition>> | undefined;
    const owned: GPUBuffer[] = [];
    const texture = device.createTexture({
      label: 'PNT parity composition QA color target',
      size: { width: 32, height: 32 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    try {
      const shader = device.createShaderModule({
        label: 'PNT parity composition QA renderer',
        code: `
struct VertexOut { @builtin(position) position: vec4<f32> };
@vertex fn vertexMain(
  @location(0) position: vec4<f32>,
  @location(1) normal: vec4<f32>,
  @location(2) tangent: vec4<f32>,
) -> VertexOut {
  var out: VertexOut;
  out.position = vec4<f32>(position.xyz, 1.0);
  return out;
}
@fragment fn fragmentMain() -> @location(0) vec4<f32> {
  return vec4<f32>(0.05, 0.8, 0.15, 1.0);
}`,
      });
      const layout = device.createPipelineLayout({ bindGroupLayouts: [] });
      const pipelines = {
        ccw: device.createRenderPipeline({
          label: 'PNT composition CCW culling pipeline',
          layout,
          vertex: { module: shader, entryPoint: 'vertexMain', buffers: [
            { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
            { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
            { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x4' }] },
          ] },
          fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
          primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
        }),
        cw: device.createRenderPipeline({
          label: 'PNT composition CW culling pipeline',
          layout,
          vertex: { module: shader, entryPoint: 'vertexMain', buffers: [
            { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
            { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
            { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x4' }] },
          ] },
          fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
          primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' },
        }),
      };

      const indices = device.createBuffer({
        label: 'PNT composition triangle indices',
        size: 8,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true,
      });
      new Uint16Array(indices.getMappedRange()).set([0, 1, 2]);
      indices.unmap();
      owned.push(indices);

      const source = {
        positions: new Float32Array([-0.6, -0.6, 0, 0.6, -0.6, 0, 0, 0.65, 0]),
        normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
        tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
        jointIndices0: new Uint32Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
        jointCount: 1,
      };
      composition = await createGltfGpuSkinningPntParityComposition(device, source, {
        drawArgs: { indexCount: 3 },
      });
      const colorReadback = device.createBuffer({
        label: 'PNT composition QA pixel readback',
        size: 32 * 256,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const positionsReadback = device.createBuffer({
        label: 'PNT composition QA positions readback',
        size: 3 * 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      owned.push(colorReadback, positionsReadback);

      const runPose = async (tx: number): Promise<{ greenPixels: number; centroidX: number; centerX: number }> => {
        const matrix = new Float32Array([
          1, 0, 0, 0,
          0, 1, 0, 0,
          0, 0, 1, 0,
          tx, 0, 0, 1,
        ]);
        const encoder = device.createCommandEncoder({ label: 'PNT + parity same-encoder QA frame' });
        const frame = composition!.beginFrame(matrix, encoder);
        const pass = encoder.beginRenderPass({
          label: 'PNT parity composed render pass',
          colorAttachments: [{
            view: texture.createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          }],
        });
        pass.setIndexBuffer(indices, 'uint16');
        frame.draw(pass, (renderPass, buffers, frontFace) => {
          renderPass.setPipeline(pipelines[frontFace]);
          renderPass.setVertexBuffer(0, buffers.positions);
          renderPass.setVertexBuffer(1, buffers.normals);
          renderPass.setVertexBuffer(2, buffers.tangents);
        });
        pass.end();
        encoder.copyTextureToBuffer(
          { texture },
          { buffer: colorReadback, bytesPerRow: 256, rowsPerImage: 32 },
          { width: 32, height: 32, depthOrArrayLayers: 1 },
        );
        encoder.copyBufferToBuffer(composition!.drawBuffers.positions, 0, positionsReadback, 0, 48);
        device.queue.submit([encoder.finish()]);
        frame.markSubmitted();
        await device.queue.onSubmittedWorkDone();

        await Promise.all([colorReadback.mapAsync(GPUMapMode.READ), positionsReadback.mapAsync(GPUMapMode.READ)]);
        const pixels = new Uint8Array(colorReadback.getMappedRange());
        let greenPixels = 0;
        let xSum = 0;
        for (let y = 0; y < 32; y += 1) {
          for (let x = 0; x < 32; x += 1) {
            const offset = y * 256 + x * 4;
            if (pixels[offset]! < 60 && pixels[offset + 1]! > 150 && pixels[offset + 2]! < 100) {
              greenPixels += 1;
              xSum += x;
            }
          }
        }
        const packedPositions = new Float32Array(positionsReadback.getMappedRange());
        const centerX = (packedPositions[0]! + packedPositions[4]! + packedPositions[8]!) / 3;
        colorReadback.unmap();
        positionsReadback.unmap();
        return { greenPixels, centroidX: greenPixels ? xSum / greenPixels : -1, centerX };
      };

      const first = await runPose(0);
      const second = await runPose(0.35);
      if (first.greenPixels < 20 || second.greenPixels < 20) {
        throw new Error('positive-parity production PNT draw was culled or failed closed unexpectedly');
      }
      if (!(second.centerX > first.centerX + 0.3)) {
        throw new Error('PNT production output did not use the current frame joint matrix');
      }
      if (!(second.centroidX > first.centroidX + 2)) {
        throw new Error('same-encoder parity-gated raster did not follow the current PNT pose');
      }
      report(
        'PASS: production PNT skin → parity producer → prerequisite-aware indirect gate → CCW/CW culling render. ' +
        'Two submitted poses moved the output; setup-only readback verified pixels and positions. ' +
        'This standalone positive-parity prototype does not enable negative/mixed PNT skinning or viewer integration.',
      );
    } catch (error) {
      report('FAIL: ' + (error instanceof Error ? error.message : String(error)));
      throw error;
    } finally {
      composition?.dispose();
      texture.destroy();
      for (const buffer of owned) {
        try { buffer.destroy(); } catch { /* Best effort after failure. */ }
      }
      device.destroy();
    }
  }
}
})().catch((error) => report('FAIL: ' + (error instanceof Error ? error.message : String(error))));
