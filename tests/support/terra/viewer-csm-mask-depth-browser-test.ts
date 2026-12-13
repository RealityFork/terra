import {
  createViewerCsmMaskDepthEncoder,
  type ViewerCsmMaskTextureBinding,
} from '../../../src/terra/viewer/lighting/viewer-csm-mask-depth.ts';
import { createCascadedDirectionalShadowMaps } from '../../../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import type { ViewerCsmMaskDraw, ViewerCsmPreparedMaskCasters } from '../../../src/terra/viewer/lighting/viewer-csm-mask-casters.ts';

const outputElement = document.querySelector<HTMLPreElement>('#result');
if (!outputElement) throw new Error('Missing MASK depth encoder browser test output.');
const output: HTMLPreElement = outputElement;

function assert(condition: boolean, message: string): void {
  if (!condition) throw new Error(message);
}

function makeTexture(device: GPUDevice, alpha: number, label: string): GPUTexture {
  const texture = device.createTexture({
    label,
    size: [1, 1, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture },
    new Uint8Array([255, 255, 255, alpha]),
    { bytesPerRow: 4, rowsPerImage: 1 },
    [1, 1, 1],
  );
  return texture;
}

function createPrepared(): ViewerCsmPreparedMaskCasters {
  const vertices = new Float32Array([
    -0.5, -1, 0.4, 0.5, 0.5, 1,
     0, -1, 0.4, 0.5, 0.5, 1,
    -0.25, 1, 0.4, 0.5, 0.5, 1,
     0, -1, 0.4, 0.5, 0.5, 1,
     0.5, -1, 0.4, 0.5, 0.5, 1,
     0.25, 1, 0.4, 0.5, 0.5, 1,
  ]);
  const uvTransform = Object.freeze({
    offset: Object.freeze([0, 0] as const),
    rotation: 0,
    scale: Object.freeze([1, 1] as const),
    texCoord: 0,
  });
  const baseDraw = {
    vertexCount: 3,
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
    materialIndex: 0,
    baseColorFactorAlpha: 1,
    alphaCutoff: 0.5,
    uvTransform,
  };
  const draws: ViewerCsmMaskDraw[] = [
    { ...baseDraw, firstVertex: 0, textureIndex: 0 },
    { ...baseDraw, firstVertex: 3, textureIndex: 1 },
  ];
  return Object.freeze({
    vertices,
    draws: Object.freeze(draws),
    vertexCount: 6,
    byteLength: vertices.byteLength,
  });
}

async function run(): Promise<void> {
  const owned: Array<GPUBuffer | GPUTexture> = [];
  let device: GPUDevice | undefined;
  let maps: Awaited<ReturnType<typeof createCascadedDirectionalShadowMaps>> | undefined;
  let mask: Awaited<ReturnType<typeof createViewerCsmMaskDepthEncoder>> | undefined;
  let pushedScope = false;
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU adapter unavailable');
    device = await adapter.requestDevice();
    device.pushErrorScope('validation');
    pushedScope = true;

    maps = await createCascadedDirectionalShadowMaps(device, { width: 4, height: 2, cascadeCount: 1 });
    const identity = new Float32Array(16);
    identity[0] = identity[5] = identity[10] = identity[15] = 1;
    const opaquePositions = new Float32Array([
      -1, -1, 0.3,
      -0.5, -1, 0.3,
      -0.75, 1, 0.3,
    ]);
    const opaqueBuffer = device.createBuffer({
      label: 'baseline opaque triangle batch',
      size: opaquePositions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(opaqueBuffer, 0, new Uint8Array(
      opaquePositions.buffer as ArrayBuffer, opaquePositions.byteOffset, opaquePositions.byteLength,
    ));
    owned.push(opaqueBuffer);

    const opaque = makeTexture(device, 255, 'caller-owned opaque baseColor texture');
    const transparent = makeTexture(device, 0, 'caller-owned transparent baseColor texture');
    owned.push(opaque, transparent);
    const sampler = device.createSampler({
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      minFilter: 'nearest',
      magFilter: 'nearest',
    });
    const bindings = new Map<number, ViewerCsmMaskTextureBinding>([
      [0, { view: opaque.createView(), sampler }],
      [1, { view: transparent.createView(), sampler }],
    ]);
    let resolveCalls = 0;
    mask = await createViewerCsmMaskDepthEncoder(
      device,
      maps.casterMatrixBindGroupLayout,
      createPrepared(),
      (index) => {
        resolveCalls += 1;
        const binding = bindings.get(index as number);
        if (!binding) throw new Error('unexpected texture index ' + index);
        return binding;
      },
    );

    const color = device.createTexture({
      label: 'depth diagnostic target',
      size: [4, 2, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    owned.push(color);
    const depthReadShader = device.createShaderModule({
      label: 'depth readback diagnostic',
      code: `
@group(0) @binding(0) var depthTexture: texture_depth_2d;
struct Out { @builtin(position) position: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) vertexIndex: u32) -> Out {
  let points = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var out: Out;
  out.position = vec4<f32>(points[vertexIndex], 0.0, 1.0);
  return out;
}
@fragment fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let coordinate = vec2<i32>(position.xy);
  let value = textureLoad(depthTexture, coordinate, 0);
  return vec4<f32>(value, 0.0, 0.0, 1.0);
}`,
    });
    const depthReadLayout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d' } }],
    });
    const depthReadPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [depthReadLayout] }),
      vertex: { module: depthReadShader, entryPoint: 'vs' },
      fragment: { module: depthReadShader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    const depthReadGroup = device.createBindGroup({
      layout: depthReadLayout,
      entries: [{ binding: 0, resource: maps.depthViews[0]! }],
    });
    const readback = device.createBuffer({
      label: 'two-pixel depth readback',
      size: 512,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    owned.push(readback);

    maps.renderCastersAndSubmit(
      [{ positions: opaqueBuffer, vertexCount: 3 }],
      [identity],
      (pass, matrixGroup) => mask!.encode(pass, matrixGroup),
    );
    const encoder = device.createCommandEncoder({ label: 'caller-owned depth readback' });
    const probe = encoder.beginRenderPass({
      label: 'depth diagnostic color pass',
      colorAttachments: [{
        view: color.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    probe.setPipeline(depthReadPipeline);
    probe.setBindGroup(0, depthReadGroup);
    probe.draw(3);
    probe.end();
    encoder.copyTextureToBuffer(
      { texture: color },
      { buffer: readback, bytesPerRow: 256, rowsPerImage: 2 },
      { width: 4, height: 2, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readback.mapAsync(GPUMapMode.READ);
    const pixels = new Uint8Array(readback.getMappedRange()).slice(0, 512);
    readback.unmap();

    const validation = await device.popErrorScope();
    pushedScope = false;
    if (validation) throw new Error('WebGPU validation: ' + validation.message);
    assert(mask.drawCount === 2 && mask.vertexCount === 6, 'encoder did not preserve MASK draw ranges');
    assert(resolveCalls === 2, 'caller-owned texture resolver should run once per referenced texture');
    assert(pixels[256]! < 240, 'baseline OPAQUE triangle did not write cascade depth: red=' + pixels[256]);
    assert(pixels[260]! < 240, 'opaque MASK texel did not write cascade depth: red=' + pixels[260]);
    assert(pixels[264]! > 240, 'transparent MASK texel unexpectedly wrote cascade depth: red=' + pixels[264]);

    mask.dispose();
    mask = undefined;
    maps.destroy();
    maps = undefined;
    assert(opaque !== undefined && transparent !== undefined, 'caller-owned textures unexpectedly became unavailable');
    output.textContent = 'PASS: one CSM map used its baseline OPAQUE draw and MASK callback in the same depth pass; opaque OPAQUE/MASK samples wrote depth and transparent MASK left clear.';
    output.dataset.status = 'pass';
  } catch (error) {
    if (pushedScope && device) {
      try {
        const validation = await device.popErrorScope();
        if (validation) {
          const detail = validation.message;
          error = new Error((error instanceof Error ? error.message : String(error)) + '; WebGPU validation: ' + detail);
        }
      } catch { /* preserve the original failure */ }
    }
    output.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    output.dataset.status = 'fail';
  } finally {
    mask?.dispose();
    maps?.destroy();
    for (const resource of owned) {
      try { resource.destroy(); } catch { /* release remaining fixture resources */ }
    }
    device?.destroy();
  }
}

void run();
