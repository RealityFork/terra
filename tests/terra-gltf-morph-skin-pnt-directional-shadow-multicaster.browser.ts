import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { createGltfGpuMorphSkinPntInstance } from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import { createDirectionalShadowMap } from '../src/terra/lighting/shadows/directional-shadow.ts';
import {
  beginGltfMorphSkinPntDirectionalCascadeSceneFrame,
  planGltfMorphSkinDirectionalShadow,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-directional-shadow.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import type { GltfGpuMorphPntPassSetup, GltfGpuMorphPntDrawBuffers } from '../src/terra/gltf/animation/gltf-morph-pnt-fail-closed.ts';
import type { GltfMorphSkinPntScenePose } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';

const result = document.querySelector<HTMLPreElement>('#result');
if (!result) throw new Error('Missing #result');
const report = (message: string) => { result!.textContent = message; };
function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

const SIZE = 64;
const CENTER_Y = 32;
const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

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

async function readPixel(device: GPUDevice, texture: GPUTexture, x: number, y: number): Promise<Uint8Array> {
  const bytesPerRow = 256;
  const readback = device.createBuffer({
    size: bytesPerRow * SIZE,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture },
      { buffer: readback, bytesPerRow, rowsPerImage: SIZE },
      { width: SIZE, height: SIZE },
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const offset = y * bytesPerRow + x * 4;
    return new Uint8Array(readback.getMappedRange()).slice(offset, offset + 4);
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}

interface Caster {
  readonly key: string;
  readonly instance: Awaited<ReturnType<typeof createGltfGpuMorphSkinPntInstance>>;
  readonly controller: ReturnType<typeof createGltfMorphSkinPntSceneController>;
  readonly model: Float32Array;
  readonly shadowUniforms: GPUBuffer[];
  readonly colorUniform: GPUBuffer;
  readonly shadowBindGroups: GPUBindGroup[];
  readonly colorBindGroup: GPUBindGroup;
  lastSample: GltfMorphSkinPntScenePose | undefined;
  shadowPose: GltfMorphSkinPntScenePose | undefined;
}

async function main(): Promise<void> {
  if (!navigator.gpu) { report('SKIP: WebGPU unavailable.'); return; }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) { report('SKIP: no WebGPU adapter.'); return; }
  const device = await adapter.requestDevice();
  const shadows: Array<Awaited<ReturnType<typeof createDirectionalShadowMap>>> = [];
  const depthProbeTargets: GPUTexture[] = [];
  let emptyPositions: GPUBuffer | undefined;
  let indexBuffer: GPUBuffer | undefined;
  let colorTarget: GPUTexture | undefined;
  const casters: Caster[] = [];

  try {
    const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true, overflowMorph: true });
    const imported = parseSkinnedSceneGLB(glb, { morphHandling: 'external' });
    assert(imported.meshInstances[0]?.primitives[0]?.material.alphaMode === 'OPAQUE',
      'generated GLB must be OPAQUE');
    const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
    const plan = planGltfMorphSkinDirectionalShadow(true, [
      { key: 'left', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
      { key: 'right', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
    ]);
    assert(plan.enabled && plan.morphSkinKeys.length === 2, 'two supported OPAQUE casters must be planned');

    const cascadeLightMatrices = [new Float32Array(IDENTITY), new Float32Array(IDENTITY)];
    cascadeLightMatrices[1]![0] = 0.9;
    cascadeLightMatrices[1]![5] = 0.9;
    shadows.push(await createDirectionalShadowMap(device, { width: SIZE, height: SIZE }));
    shadows.push(await createDirectionalShadowMap(device, { width: SIZE, height: SIZE }));
    emptyPositions = device.createBuffer({ size: 4, usage: GPUBufferUsage.VERTEX });
    const shadowShader = device.createShaderModule({ code: `
      struct Transform { mvp: mat4x4<f32> };
      @group(0) @binding(0) var<uniform> transform: Transform;
      @vertex fn vs(@location(0) position: vec4<f32>) -> @builtin(position) vec4<f32> {
        return transform.mvp * vec4<f32>(position.xyz, 1.0);
      }
    ` });
    const shadowPipeline = device.createRenderPipeline({
      label: 'multi-caster directional depth pipeline',
      layout: 'auto',
      vertex: {
        module: shadowShader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    const colorShader = device.createShaderModule({ code: `
      struct TransformAndColor { model: mat4x4<f32>, color: vec4<f32> };
      @group(0) @binding(0) var<uniform> data: TransformAndColor;
      @vertex fn vs(@location(0) position: vec4<f32>) -> @builtin(position) vec4<f32> {
        return data.model * vec4<f32>(position.xyz, 1.0);
      }
      @fragment fn fs() -> @location(0) vec4<f32> { return data.color; }
    ` });
    const colorPipeline = device.createRenderPipeline({
      label: 'multi-caster paired color pipeline',
      layout: 'auto',
      vertex: {
        module: colorShader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
      },
      fragment: { module: colorShader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    const probeShader = device.createShaderModule({ code: `
      @group(0) @binding(0) var shadowDepth: texture_depth_2d;
      @vertex fn vs(@builtin(vertex_index) vertexIndex: u32) -> @builtin(position) vec4<f32> {
        var positions = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
        return vec4<f32>(positions[vertexIndex], 0.0, 1.0);
      }
      @fragment fn fs() -> @location(0) vec4<f32> {
        let leftDepth = textureLoad(shadowDepth, vec2<i32>(16, ${CENTER_Y}), 0);
        let rightDepth = textureLoad(shadowDepth, vec2<i32>(48, ${CENTER_Y}), 0);
        return vec4<f32>(leftDepth, rightDepth, 1.0, 1.0);
      }
    ` });
    const probePipeline = device.createRenderPipeline({
      label: 'multi-caster shadow depth diagnostic',
      layout: 'auto',
      vertex: { module: probeShader, entryPoint: 'vs' },
      fragment: { module: probeShader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    const probeBindGroups = shadows.map((cascade) => device.createBindGroup({
      layout: probePipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: cascade.depthView }],
    }));

    const colors = [
      new Float32Array([0.95, 0.08, 0.08, 1]),
      new Float32Array([0.08, 0.95, 0.08, 1]),
    ];
    const translations = [-0.5, 0.5];
    for (let i = 0; i < 2; i += 1) {
      const instance = await createGltfGpuMorphSkinPntInstance(device, prepared);
      const controller = createGltfMorphSkinPntSceneController(glb, prepared);
      controller.selectClip(0);
      const model = new Float32Array(IDENTITY);
      model[12] = translations[i]!;
      model[13] = i === 0 ? -0.04 : 0.04;
      const shadowUniforms = cascadeLightMatrices.map(() =>
        device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
      const colorUniform = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const shadowBindGroups = shadowUniforms.map((buffer) => device.createBindGroup({
        layout: shadowPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer } }],
      }));
      const colorBindGroup = device.createBindGroup({
        layout: colorPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: colorUniform } }],
      });
      casters.push({
        key: i === 0 ? 'left' : 'right',
        instance,
        controller,
        model,
        shadowUniforms,
        colorUniform,
        shadowBindGroups,
        colorBindGroup,
        lastSample: undefined,
        shadowPose: undefined,
      });
    }

    const indexBytes = new Uint8Array(
      prepared.morph.indices.buffer,
      prepared.morph.indices.byteOffset,
      prepared.morph.indices.byteLength,
    );
    indexBuffer = device.createBuffer({
      label: 'shared generated GLB indices',
      size: Math.max(4, Math.ceil(indexBytes.byteLength / 4) * 4),
      usage: GPUBufferUsage.INDEX,
      mappedAtCreation: true,
    });
    new Uint8Array(indexBuffer.getMappedRange()).set(indexBytes);
    indexBuffer.unmap();

    const items = casters.map((caster, index) => ({
      key: caster.key,
      instance: caster.instance,
      controller: {
        sample(timeSeconds: number) {
          const pose = caster.controller.sample(timeSeconds);
          caster.lastSample = pose;
          return index === 0 && invalidLeft ? { ...pose, weights: new Float32Array([2, 0]) } : pose;
        },
      },
      modelMatrix: caster.model,
      setupShadowDrawState(
        state: GltfGpuMorphPntPassSetup,
        buffers: GltfGpuMorphPntDrawBuffers,
        pose: GltfMorphSkinPntScenePose,
        modelToLightClip: Float32Array,
        cascadeIndex?: number,
      ) {
        assert(pose === caster.lastSample && pose.timeSeconds === 0.5,
          caster.key + ' shadow cascade received a different pose/time');
        assert(cascadeIndex === 0 || cascadeIndex === 1, 'cascade index missing from shadow callback');
        const scale = cascadeIndex === 0 ? 1 : 0.9;
        assert(modelToLightClip[12] === Math.fround(caster.model[12]! * scale) &&
          modelToLightClip[13] === Math.fround(caster.model[13]! * scale),
          caster.key + ' cascade received the wrong model transform');
        caster.shadowPose = pose;
        device.queue.writeBuffer(caster.shadowUniforms[cascadeIndex], 0, modelToLightClip);
        state.setPipeline(shadowPipeline);
        state.setBindGroup(0, caster.shadowBindGroups[cascadeIndex]!);
        state.setVertexBuffer(0, buffers.positions);
        state.setIndexBuffer(indexBuffer!, prepared.morph.indexFormat);
      },
      setupColorDrawState(
        state: GltfGpuMorphPntPassSetup,
        buffers: GltfGpuMorphSkinPntDrawBuffers,
        pose: GltfMorphSkinPntScenePose,
        modelMatrix: Float32Array,
      ) {
        assert(pose === caster.lastSample && pose === caster.shadowPose && pose.timeSeconds === 0.5,
          caster.key + ' color role did not reuse the exact shadow pose');
        assert(modelMatrix[12] === caster.model[12] && modelMatrix[13] === caster.model[13],
          caster.key + ' color role received the wrong model transform');
        const data = new Float32Array(20);
        data.set(modelMatrix, 0);
        data.set(colors[index]!, 16);
        device.queue.writeBuffer(caster.colorUniform, 0, data);
        state.setPipeline(colorPipeline);
        state.setBindGroup(0, caster.colorBindGroup);
        state.setVertexBuffer(0, buffers.positions);
        state.setIndexBuffer(indexBuffer!, prepared.morph.indexFormat);
      },
    }));

    let invalidLeft = false;
    const cascadeRoles = ['shadow-cascade-0', 'shadow-cascade-1'] as const;
    const submit = (invalid: boolean): void => {
      invalidLeft = invalid;
      for (const caster of casters) {
        caster.lastSample = undefined;
        caster.shadowPose = undefined;
      }
      const frame = beginGltfMorphSkinPntDirectionalCascadeSceneFrame(
        plan, items, 0.5, cascadeLightMatrices,
      );
      const encoder = device.createCommandEncoder({ label: 'two-caster multi-cascade morph-skin frame' });
      try {
        frame.encode(encoder);
        for (let cascadeIndex = 0; cascadeIndex < shadows.length; cascadeIndex += 1) {
          shadows[cascadeIndex]!.encodeCasters(
            encoder, emptyPositions!, 0, cascadeLightMatrices[cascadeIndex]!,
          );
          const depthPass = encoder.beginRenderPass({
            label: 'both casters into cascade ' + cascadeIndex,
            colorAttachments: [],
            depthStencilAttachment: {
              view: shadows[cascadeIndex]!.depthView,
              depthLoadOp: 'load',
              depthStoreOp: 'store',
            },
          });
          frame.drawPass(cascadeRoles[cascadeIndex]!, encoder, depthPass);
          depthPass.end();
        }
        const colorPass = encoder.beginRenderPass({
          label: 'both casters into shared color pass',
          colorAttachments: [{
            view: colorTarget!.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          }],
        });
        frame.drawPass('color', encoder, colorPass);
        colorPass.end();
        for (let cascadeIndex = 0; cascadeIndex < shadows.length; cascadeIndex += 1) {
          const probePass = encoder.beginRenderPass({
            label: 'diagnose both depth locations in cascade ' + cascadeIndex,
            colorAttachments: [{
              view: depthProbeTargets[cascadeIndex]!.createView(),
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 1, g: 1, b: 1, a: 1 },
            }],
          });
          probePass.setPipeline(probePipeline);
          probePass.setBindGroup(0, probeBindGroups[cascadeIndex]!);
          probePass.draw(3);
          probePass.end();
        }
        device.queue.submit([encoder.finish()]);
        frame.commit();
      } catch (error) {
        frame.cancel();
        throw error;
      }
    };

    colorTarget = device.createTexture({
      label: 'multi-caster color result',
      size: [SIZE, SIZE, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    for (let index = 0; index < cascadeLightMatrices.length; index += 1) {
      depthProbeTargets.push(device.createTexture({
        label: 'cascade ' + index + ' two-location depth probe result',
        size: [SIZE, SIZE, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      }));
    }

    submit(false);
    const leftColor = await readPixel(device, colorTarget, 16, CENTER_Y);
    const rightColor = await readPixel(device, colorTarget, 48, CENTER_Y);
    const safeDepths = await Promise.all(depthProbeTargets.map(target => readPixel(device, target, 32, CENTER_Y)));
    const args = await Promise.all(casters.map(async caster => new Uint32Array(await readBuffer(device, caster.instance.indirectArgsBuffer, 20))));
    for (let i = 0; i < 2; i += 1) {
      assert(args[i]![0] === 3 && args[i]![1] === 1, casters[i]!.key + ' valid caster indirect args are incorrect');
    }
    assert(leftColor[0]! > 180 && leftColor[1]! < 60,
      'left caster must shade at its own translated sample with red uniform, got ' + [...leftColor].join(','));
    assert(rightColor[1]! > 180 && rightColor[0]! < 60,
      'right caster must shade at its own translated sample with green uniform, got ' + [...rightColor].join(','));
    for (let cascadeIndex = 0; cascadeIndex < safeDepths.length; cascadeIndex += 1) {
      assert(safeDepths[cascadeIndex]![0]! < 250 && safeDepths[cascadeIndex]![1]! < 250,
        'cascade ' + cascadeIndex + ' must contain both translated casters; sampled RGBA ' + [...safeDepths[cascadeIndex]!].join(','));
    }

    submit(true);
    const invalidLeftColor = await readPixel(device, colorTarget, 16, CENTER_Y);
    const validRightColor = await readPixel(device, colorTarget, 48, CENTER_Y);
    const failedDepths = await Promise.all(depthProbeTargets.map(target => readPixel(device, target, 32, CENTER_Y)));
    const failedArgs = await Promise.all(casters.map(async caster => new Uint32Array(await readBuffer(device, caster.instance.indirectArgsBuffer, 20))));
    assert(failedArgs[0]![0] === 3 && failedArgs[0]![1] === 0, 'invalid left pose must suppress every cascade and color draw');
    assert(failedArgs[1]![0] === 3 && failedArgs[1]![1] === 1, 'valid right pose must retain every cascade and color draw');
    assert(invalidLeftColor[0] === 0 && invalidLeftColor[1] === 0 && invalidLeftColor[2] === 0,
      'invalid left caster must not leave stale color; got ' + [...invalidLeftColor].join(','));
    assert(validRightColor[1]! > 180 && validRightColor[0]! < 60,
      'unrelated valid right caster must still draw; got ' + [...validRightColor].join(','));
    for (let cascadeIndex = 0; cascadeIndex < failedDepths.length; cascadeIndex += 1) {
      assert(failedDepths[cascadeIndex]![0] === 255 && failedDepths[cascadeIndex]![1]! < 250,
        'invalid left depth must stay clear in cascade ' + cascadeIndex + ' while right depth is written; got ' + [...failedDepths[cascadeIndex]!].join(','));
    }

    report('PASS: two generated-GLB casters used independent per-cascade and color uniforms with one pose/gate; both cascades and color draw, then one invalid caster is suppressed across every role while its peer remains visible. Setup-only readback; one shared encoder; no viewer integration.');
  } finally {
    for (const caster of casters) {
      caster.controller.dispose();
      caster.instance.dispose();
      for (const uniform of caster.shadowUniforms) uniform.destroy();
      caster.colorUniform.destroy();
    }
    for (const cascade of shadows) cascade.destroy();
    emptyPositions?.destroy();
    indexBuffer?.destroy();
    colorTarget?.destroy();
    for (const target of depthProbeTargets) target.destroy();
    device.destroy();
  }
}
void main().catch((error: unknown) => report('FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error))));
