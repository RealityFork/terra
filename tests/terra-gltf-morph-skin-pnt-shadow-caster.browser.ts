import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { createGltfGpuMorphSkinPntInstance } from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import { beginGltfMorphSkinPntShadowCasterFrame } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-shadow-caster.ts';

const result = document.querySelector<HTMLPreElement>('#result');
if (!result) throw new Error('Missing #result');
const report = (message: string) => { result!.textContent = message; };
function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

async function readBuffer(device: GPUDevice, source: GPUBuffer, size: number): Promise<ArrayBuffer> {
  const readback = device.createBuffer({
    size: Math.ceil(size / 4) * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return readback.getMappedRange().slice(0);
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}

async function readCenterDepth(device: GPUDevice, texture: GPUTexture, width: number): Promise<number> {
  const bytesPerRow = 256;
  const readback = device.createBuffer({
    size: bytesPerRow * width,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture, aspect: 'depth-only' },
      { buffer: readback, bytesPerRow, rowsPerImage: width },
      { width, height: width },
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const offset = Math.floor(width / 2) * bytesPerRow + Math.floor(width / 2) * 4;
    return new DataView(readback.getMappedRange()).getFloat32(offset, true);
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}

async function readCenterColor(device: GPUDevice, texture: GPUTexture, width: number): Promise<Uint8Array> {
  const bytesPerRow = 256;
  const readback = device.createBuffer({
    size: bytesPerRow * width,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture },
      { buffer: readback, bytesPerRow, rowsPerImage: width },
      { width, height: width },
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const offset = Math.floor(width / 2) * bytesPerRow + Math.floor(width / 2) * 4;
    return new Uint8Array(readback.getMappedRange()).slice(offset, offset + 4);
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}

async function main(): Promise<void> {
  if (!navigator.gpu) { report('SKIP: WebGPU unavailable.'); return; }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) { report('SKIP: no WebGPU adapter.'); return; }
  const device = await adapter.requestDevice();
  let instance: Awaited<ReturnType<typeof createGltfGpuMorphSkinPntInstance>> | undefined;
  let indexBuffer: GPUBuffer | undefined;
  let mvpBuffer: GPUBuffer | undefined;
  let depthTexture: GPUTexture | undefined;
  let colorTexture: GPUTexture | undefined;
  let controller: ReturnType<typeof createGltfMorphSkinPntSceneController> | undefined;
  try {
    // One generated animated OPAQUE GLB enters the same production morph→skin path
    // used by the scene controller. Overflow is used only for the invalid frame.
    const glb = buildMorphSkinPntAnimatedGlb({ overflowMorph: true });
    const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
    const parsed = await import('../src/terra/gltf/animation/gltf-skinned-scene.ts').then(module =>
      module.parseSkinnedSceneGLB(glb, { morphHandling: 'external' }));
    assert(parsed.meshInstances[0]?.primitives[0]?.material.alphaMode === 'OPAQUE',
      'fixture must be a static OPAQUE shadow-caster subset');
    controller = createGltfMorphSkinPntSceneController(glb, prepared);
    instance = await createGltfGpuMorphSkinPntInstance(device, prepared);

    const indexBytes = new Uint8Array(prepared.morph.indices.buffer, prepared.morph.indices.byteOffset, prepared.morph.indices.byteLength);
    indexBuffer = device.createBuffer({
      label: 'generated GLB shadow indices',
      size: Math.max(4, Math.ceil(indexBytes.byteLength / 4) * 4),
      usage: GPUBufferUsage.INDEX,
      mappedAtCreation: true,
    });
    new Uint8Array(indexBuffer.getMappedRange()).set(indexBytes);
    indexBuffer.unmap();

    mvpBuffer = device.createBuffer({
      label: 'shadow light view-projection matrix',
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    // Identity is a valid light clip transform for this test triangle.
    device.queue.writeBuffer(mvpBuffer, 0, new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]));

    const shader = device.createShaderModule({ code: `
      struct ShadowParams { lightViewProjection: mat4x4<f32> };
      @group(0) @binding(0) var<uniform> params: ShadowParams;
      @vertex fn vs(@location(0) position: vec4<f32>) -> @builtin(position) vec4<f32> {
        return params.lightViewProjection * vec4<f32>(position.xyz, 1.0);
      }
    ` });
    const pipeline = device.createRenderPipeline({
      label: 'morph-skin fail-closed shadow caster',
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: mvpBuffer } }],
    });
    const colorShader = device.createShaderModule({ code: `
      @vertex fn vs(@location(0) position: vec4<f32>) -> @builtin(position) vec4<f32> {
        return vec4<f32>(position.xyz, 1.0);
      }
      @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.2, 0.8, 0.3, 1.0); }
    ` });
    const colorPipeline = device.createRenderPipeline({
      label: 'same-pose morph-skin color draw',
      layout: 'auto',
      vertex: {
        module: colorShader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
      },
      fragment: { module: colorShader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    colorTexture = device.createTexture({
      label: 'setup-only same-frame color target',
      size: [32, 32, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const colorView = colorTexture.createView();
    depthTexture = device.createTexture({
      label: 'setup-only shadow depth target',
      size: [32, 32, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const depthView = depthTexture.createView();

    const renderBoth = (weights: ArrayLike<number>, jointMatrices: ArrayLike<number>): void => {
      const frame = beginGltfMorphSkinPntShadowCasterFrame(instance!, weights, jointMatrices);
      const encoder = device.createCommandEncoder({ label: 'morph-skin, shadow, and color shared encoder' });
      try {
        frame.encodeShadow(encoder, {
          label: 'same-frame fail-closed shadow depth pass',
          colorAttachments: [],
          depthStencilAttachment: {
            view: depthView,
            depthLoadOp: 'clear',
            depthStoreOp: 'store',
            depthClearValue: 1,
          },
        }, (state, buffers) => {
          state.setPipeline(pipeline);
          state.setBindGroup(0, bindGroup);
          state.setVertexBuffer(0, buffers.positions);
          state.setIndexBuffer(indexBuffer!, prepared.morph.indexFormat);
        });
        frame.encodeColor(encoder, {
          label: 'same-frame gated color pass',
          colorAttachments: [{
            view: colorView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          }],
        }, (state, buffers) => {
          state.setPipeline(colorPipeline);
          state.setVertexBuffer(0, buffers.positions);
          state.setIndexBuffer(indexBuffer!, prepared.morph.indexFormat);
        });
        device.queue.submit([encoder.finish()]);
        frame.commit();
      } catch (error) {
        // The encoder is not submitted. Cancel only after abandoning it.
        frame.cancel();
        throw error;
      }
    };

    const pose = controller.selectClip(0);
    renderBoth([0, 0], pose.jointMatrices);
    const safeDepth = await readCenterDepth(device, depthTexture, 32);
    const safeColor = await readCenterColor(device, colorTexture, 32);
    const safeArgs = new Uint32Array(await readBuffer(device, instance.indirectArgsBuffer, 20));
    assert(safeArgs[0] === 3 && safeArgs[1] === 1, 'valid GLB pose must enable exactly the indexed primitive');
    assert(Number.isFinite(safeDepth) && safeDepth < 1, 'valid shadow caster must write depth; got ' + safeDepth);
    assert(safeColor[1]! > 150 && safeColor[0]! < 100, 'same token color draw must shade center green; got ' + [...safeColor].join(','));

    // A finite input weight that overflows the generated morph target is detected
    // by the producer, and the same encoder's gate writes instanceCount=0.
    renderBoth([2, 0], pose.jointMatrices);
    const invalidDepth = await readCenterDepth(device, depthTexture, 32);
    const invalidColor = await readCenterColor(device, colorTexture, 32);
    const invalidArgs = new Uint32Array(await readBuffer(device, instance.indirectArgsBuffer, 20));
    assert(invalidArgs[0] === 3 && invalidArgs[1] === 0, 'invalid PNT status must suppress both indirect draws');
    assert(invalidDepth === 1, 'invalid shadow pose must leave the freshly-cleared depth untouched; got ' + invalidDepth);
    assert(invalidColor[0] === 0 && invalidColor[1] === 0 && invalidColor[2] === 0,
      'invalid color draw must leave the freshly-cleared target untouched; got ' + [...invalidColor].join(','));

    renderBoth([0, 0], pose.jointMatrices);
    const recoveryDepth = await readCenterDepth(device, depthTexture, 32);
    const recoveryColor = await readCenterColor(device, colorTexture, 32);
    const recoveryArgs = new Uint32Array(await readBuffer(device, instance.indirectArgsBuffer, 20));
    assert(recoveryArgs[0] === 3 && recoveryArgs[1] === 1 && recoveryDepth < 1 &&
      recoveryColor[1]! > 150 && recoveryColor[0]! < 100,
      'valid recovery pose must replace invalid state in both passes');

    report('PASS: generated OPAQUE GLB morph→skin PNT output drove shadow and color draws from one shared pose/token; invalid morph suppressed both draws and left targets cleared; recovery redrew both. Setup-only readback; no viewer integration.');
  } finally {
    controller?.dispose();
    instance?.dispose();
    indexBuffer?.destroy();
    mvpBuffer?.destroy();
    depthTexture?.destroy();
    colorTexture?.destroy();
    device.destroy();
  }
}
void main().catch((error: unknown) => report('FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error))));
