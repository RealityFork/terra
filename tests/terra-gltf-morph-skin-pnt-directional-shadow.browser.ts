import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { createGltfGpuMorphSkinPntInstance } from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import { createDirectionalShadowMap } from '../src/terra/lighting/shadows/directional-shadow.ts';
import {
  beginGltfMorphSkinPntDirectionalShadowSceneFrame,
  planGltfMorphSkinDirectionalShadow,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-directional-shadow.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';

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

async function readColorPixel(device: GPUDevice, texture: GPUTexture, width: number): Promise<Uint8Array> {
  const bytesPerRow = 256;
  const readback = device.createBuffer({
    size: bytesPerRow * width,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer: readback, bytesPerRow, rowsPerImage: width }, { width, height: width });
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
  let shadow: Awaited<ReturnType<typeof createDirectionalShadowMap>> | undefined;
  let instance: Awaited<ReturnType<typeof createGltfGpuMorphSkinPntInstance>> | undefined;
  let controller: ReturnType<typeof createGltfMorphSkinPntSceneController> | undefined;
  let emptyPositions: GPUBuffer | undefined;
  let indexBuffer: GPUBuffer | undefined;
  let shadowUniform: GPUBuffer | undefined;
  let colorUniform: GPUBuffer | undefined;
  let colorTarget: GPUTexture | undefined;
  let depthProbeTarget: GPUTexture | undefined;
  try {
    const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true, overflowMorph: true });
    const imported = parseSkinnedSceneGLB(glb, { morphHandling: 'external' });
    assert(imported.meshInstances[0]?.primitives[0]?.material.alphaMode === 'OPAQUE',
      'generated GLB must be OPAQUE for this caster subset');
    const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
    controller = createGltfMorphSkinPntSceneController(glb, prepared);
    const initialPose = controller.selectClip(0);
    instance = await createGltfGpuMorphSkinPntInstance(device, prepared);
    const candidatePlan = planGltfMorphSkinDirectionalShadow(true, [
      { key: 'glb-morph-skin', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
    ]);
    assert(candidatePlan.enabled, 'supported OPAQUE GLB must enable the opt-in plan');

    shadow = await createDirectionalShadowMap(device, { width: 32, height: 32 });
    emptyPositions = device.createBuffer({
      label: 'no static caster vertices in generated fixture',
      size: 4,
      usage: GPUBufferUsage.VERTEX,
    });
    shadowUniform = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    colorUniform = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const identity = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]);

    const shadowShader = device.createShaderModule({ code: `
      struct Transform { mvp: mat4x4<f32> };
      @group(0) @binding(0) var<uniform> transform: Transform;
      @vertex fn vs(@location(0) position: vec4<f32>) -> @builtin(position) vec4<f32> {
        return transform.mvp * vec4<f32>(position.xyz, 1.0);
      }
    ` });
    const shadowPipeline = device.createRenderPipeline({
      label: 'viewer-compatible morph-skin directional caster',
      layout: 'auto',
      vertex: {
        module: shadowShader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const shadowBindGroup = device.createBindGroup({
      layout: shadowPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: shadowUniform } }],
    });

    const colorShader = device.createShaderModule({ code: `
      struct Transform { model: mat4x4<f32> };
      @group(0) @binding(0) var<uniform> transform: Transform;
      @vertex fn vs(@location(0) position: vec4<f32>) -> @builtin(position) vec4<f32> {
        return transform.model * vec4<f32>(position.xyz, 1.0);
      }
      @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.15, 0.75, 0.25, 1.0); }
    ` });
    const colorPipeline = device.createRenderPipeline({
      label: 'viewer-compatible color pass consuming same morph-skin token',
      layout: 'auto',
      vertex: {
        module: colorShader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
      },
      fragment: { module: colorShader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const colorBindGroup = device.createBindGroup({
      layout: colorPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: colorUniform } }],
    });

    colorTarget = device.createTexture({
      label: 'setup-only color pass result',
      size: [32, 32, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const colorView = colorTarget.createView();
    depthProbeTarget = device.createTexture({
      label: 'setup-only depth probe color result',
      size: [32, 32, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const probeShader = device.createShaderModule({ code: `
      @group(0) @binding(0) var shadowDepth: texture_depth_2d;
      @vertex fn vs(@builtin(vertex_index) vertexIndex: u32) -> @builtin(position) vec4<f32> {
        var positions = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
        return vec4<f32>(positions[vertexIndex], 0.0, 1.0);
      }
      @fragment fn fs() -> @location(0) vec4<f32> {
        let depth = textureLoad(shadowDepth, vec2<i32>(16, 16), 0);
        return vec4<f32>(depth, depth, depth, 1.0);
      }
    ` });
    const probePipeline = device.createRenderPipeline({
      label: 'setup-only directional depth probe',
      layout: 'auto',
      vertex: { module: probeShader, entryPoint: 'vs' },
      fragment: { module: probeShader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    const probeBindGroup = device.createBindGroup({
      layout: probePipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: shadow.depthView }],
    });

    let forceInvalidMorph = false;
    const sceneItem = {
      key: 'glb-morph-skin',
      instance,
      controller: {
        sample(timeSeconds: number) {
          const pose = controller!.sample(timeSeconds);
          return forceInvalidMorph
            ? { ...pose, weights: new Float32Array([2, 0]) }
            : pose;
        },
      },
      modelMatrix: identity,
      setupShadowDrawState(state: import('../src/terra/gltf/animation/gltf-morph-pnt-fail-closed.ts').GltfGpuMorphPntPassSetup,
        buffers: import('../src/terra/gltf/animation/gltf-morph-pnt-fail-closed.ts').GltfGpuMorphPntDrawBuffers,
        _pose: unknown, modelToLightClip: Float32Array) {
        device.queue.writeBuffer(shadowUniform!, 0, modelToLightClip);
        state.setPipeline(shadowPipeline);
        state.setBindGroup(0, shadowBindGroup);
        state.setVertexBuffer(0, buffers.positions);
        state.setIndexBuffer(indexBuffer!, prepared.morph.indexFormat);
      },
      setupColorDrawState(state: import('../src/terra/gltf/animation/gltf-morph-pnt-fail-closed.ts').GltfGpuMorphPntPassSetup,
        buffers: import('../src/terra/gltf/animation/gltf-morph-pnt-fail-closed.ts').GltfGpuMorphPntDrawBuffers,
        _pose: unknown, modelMatrix: Float32Array) {
        device.queue.writeBuffer(colorUniform!, 0, modelMatrix);
        state.setPipeline(colorPipeline);
        state.setBindGroup(0, colorBindGroup);
        state.setVertexBuffer(0, buffers.positions);
        state.setIndexBuffer(indexBuffer!, prepared.morph.indexFormat);
      },
    };
    const indexBytes = new Uint8Array(prepared.morph.indices.buffer, prepared.morph.indices.byteOffset, prepared.morph.indices.byteLength);
    indexBuffer = device.createBuffer({
      label: 'generated GLB directional caster indices',
      size: Math.max(4, Math.ceil(indexBytes.byteLength / 4) * 4),
      usage: GPUBufferUsage.INDEX,
      mappedAtCreation: true,
    });
    new Uint8Array(indexBuffer.getMappedRange()).set(indexBytes);
    indexBuffer.unmap();

    const makeFrame = (invalid: boolean): ReturnType<typeof beginGltfMorphSkinPntDirectionalShadowSceneFrame> => {
      forceInvalidMorph = invalid;
      return beginGltfMorphSkinPntDirectionalShadowSceneFrame(candidatePlan, [sceneItem], 0.5, identity);
    };
    const submitFrame = (invalid: boolean): void => {
      const frame = makeFrame(invalid);
      const encoder = device.createCommandEncoder({ label: 'same-frame morph-skin directional shadow plus color' });
      try {
        frame.encode(encoder);
        // Existing directional shadow map owns the depth view and clears it once;
        // the gated animated caster loads that freshly-cleared depth in the next pass.
        shadow!.encodeCasters(encoder, emptyPositions!, 0, identity);
        const shadowPass = encoder.beginRenderPass({
          label: 'gated morph-skin draw into directional-shadow map',
          colorAttachments: [],
          depthStencilAttachment: {
            view: shadow!.depthView,
            depthLoadOp: 'load',
            depthStoreOp: 'store',
          },
        });
        frame.drawPass('shadow', encoder, shadowPass);
        shadowPass.end();
        const colorPass = encoder.beginRenderPass({
          label: 'paired color pass',
          colorAttachments: [{
            view: colorView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          }],
        });
        frame.drawPass('color', encoder, colorPass);
        colorPass.end();
        const probePass = encoder.beginRenderPass({
          label: 'sample generated directional-shadow depth',
          colorAttachments: [{
            view: depthProbeTarget!.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 1, g: 1, b: 1, a: 1 },
          }],
        });
        probePass.setPipeline(probePipeline);
        probePass.setBindGroup(0, probeBindGroup);
        probePass.draw(3);
        probePass.end();
        device.queue.submit([encoder.finish()]);
        frame.commit();
      } catch (error) {
        frame.cancel();
        throw error;
      }
    };

    submitFrame(false);
    const safeColor = await readColorPixel(device, colorTarget, 32);
    const safeDepthProbe = await readColorPixel(device, depthProbeTarget, 32);
    const safeArgs = new Uint32Array(await readBuffer(device, instance.indirectArgsBuffer, 20));
    assert(safeArgs[0] === 3 && safeArgs[1] === 1, 'valid pose must enable same primitive in both passes');
    assert(safeColor[1]! > 140 && safeColor[0]! < 80, 'color role must draw from shared PNT outputs; got ' + [...safeColor].join(','));
    assert(safeDepthProbe[0]! < 250, 'directional depth map must contain the same pose; sampled RGBA ' + [...safeDepthProbe].join(','));

    submitFrame(true);
    const invalidColor = await readColorPixel(device, colorTarget, 32);
    const invalidDepthProbe = await readColorPixel(device, depthProbeTarget, 32);
    const invalidArgs = new Uint32Array(await readBuffer(device, instance.indirectArgsBuffer, 20));
    assert(invalidArgs[0] === 3 && invalidArgs[1] === 0, 'invalid pose must suppress shadow and color indirect draws');
    assert(invalidColor[0] === 0 && invalidColor[1] === 0 && invalidColor[2] === 0,
      'invalid color pass must remain clear; got ' + [...invalidColor].join(','));
    assert(invalidDepthProbe[0] === 255,
      'invalid depth caster must leave the map clear at one; got ' + [...invalidDepthProbe].join(','));

    submitFrame(false);
    const recoveredColor = await readColorPixel(device, colorTarget, 32);
    const recoveredDepthProbe = await readColorPixel(device, depthProbeTarget, 32);
    const recoveredArgs = new Uint32Array(await readBuffer(device, instance.indirectArgsBuffer, 20));
    assert(recoveredArgs[0] === 3 && recoveredArgs[1] === 1, 'valid recovery pose must re-enable both indirect draws');
    assert(recoveredColor[1]! > 140 && recoveredColor[0]! < 80,
      'recovery color pass must draw again; got ' + [...recoveredColor].join(','));
    assert(recoveredDepthProbe[0]! < 250,
      'recovery shadow pass must write depth again; got ' + [...recoveredDepthProbe].join(','));

    report('PASS: generated OPAQUE animated GLB wrote directional-shadow depth and color pixels from one shared pose/gate; invalid pose suppressed both, and a later valid pose restored both. Setup-only readback; no viewer integration.');
  } finally {
    controller?.dispose();
    instance?.dispose();
    shadow?.destroy();
    emptyPositions?.destroy();
    indexBuffer?.destroy();
    shadowUniform?.destroy();
    colorUniform?.destroy();
    colorTarget?.destroy();
    depthProbeTarget?.destroy();
    device.destroy();
  }
}
void main().catch((error: unknown) => report('FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error))));
