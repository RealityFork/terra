import {
  terraViewerSsaoShader,
  terraViewerShadowSsaoShader,
} from '../../../src/terra/viewer/materials/viewer-shader.ts';
import { createViewerPbrPipelineLayouts } from '../../../src/terra/viewer/viewer-pipeline-layouts.ts';
import { createTerraViewerSsaoLayouts } from '../../../src/terra/postprocess/ssao-viewer-layouts.ts';

const UNIFORM_BUFFER_USAGE = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
const PIXEL_BYTES = 256;

function assertNear(actual: number, expected: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > 0.015) {
    throw new Error(label + ': expected ' + expected + ', got ' + actual);
  }
}
function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
function halfToFloat(value: number): number {
  const sign = (value & 0x8000) ? -1 : 1;
  const exponent = (value >> 10) & 0x1f;
  const fraction = value & 0x3ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (fraction / 1024);
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}
function testShader(source: string, direct: number, shadowDirect?: number): string {
  const call = `  let direct = terraPbrDirectLighting(
    baseColorLinear,
    metallic,
    roughness,
    normal,
    viewDirection,
    toLight,
    scene.lightRadiance.rgb,
    distanceToLight,
    scene.lightPositionRange.w
  );`;
  let result = source.replace(call, '  let direct = vec3<f32>(' + direct + '.0);');
  if (result === source) throw new Error('Could not instrument production direct-light call.');
  if (shadowDirect !== undefined) {
    const shadowed = '    linearRadiance = directionalDirect * terraDirectionalShadow(shadowClip, 0.001);';
    result = result.replace(shadowed, '    linearRadiance = vec3<f32>(' + shadowDirect + '.0);');
    if (result.indexOf('directionalDirect * terraDirectionalShadow') >= 0) {
      throw new Error('Could not instrument production shadowed-direct call.');
    }
  }
  return result;
}
async function makePipeline(
  device: GPUDevice,
  code: string,
  layout: GPUPipelineLayout,
): Promise<GPURenderPipeline> {
  const module = device.createShaderModule({ label: 'Production viewer shader with deterministic direct fixture', code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((item) => item.type === 'error');
  if (errors.length) throw new Error('Production viewer SSAO WGSL compilation failed: ' + errors.map((item) => item.message).join('; '));
  return device.createRenderPipeline({
    label: 'Terra viewer SSAO lighting numerical fixture',
    layout,
    vertex: {
      module, entryPoint: 'vertexMain',
      buffers: [{ arrayStride: 64, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
        { shaderLocation: 3, offset: 32, format: 'float32x4' },
        { shaderLocation: 4, offset: 48, format: 'float32x4' },
      ] }],
    },
    fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
  });
}
function makeTexture(device: GPUDevice, rgba: readonly number[], label: string): GPUTexture {
  const texture = device.createTexture({
    label, size: [1, 1, 1], format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture },
    new Uint8Array(rgba.map((value) => Math.round(value * 255))),
    { bytesPerRow: 4, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 1 },
  );
  return texture;
}

export async function runTerraSsaoLightingGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const device = await adapter.requestDevice();
  const owned: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  try {
    const sceneUniformBytes = 112;
    const diffuseUniformBytes = 160;
    const shadowUniformBytes = 96;
    const materialUniformBytes = 160;
    const modelUniformBytes = 144;
    const base = createViewerPbrPipelineLayouts(device, {
      sceneUniformBytes, diffuseShUniformBytes: diffuseUniformBytes, shadowUniformBytes,
      materialUniformBytes, modelUniformBytes,
    });
    const ssao = createTerraViewerSsaoLayouts(device, {
      scene: base.scene, material: base.material, model: base.model,
    });
    const directPipeline = await makePipeline(
      device, testShader(terraViewerSsaoShader, 4), ssao.direct,
    );
    const shadowPipeline = await makePipeline(
      device, testShader(terraViewerShadowSsaoShader, 4, 2), ssao.shadowed,
    );
    const buffer = (label: string, size: number): GPUBuffer => {
      const result = device.createBuffer({ label, size, usage: UNIFORM_BUFFER_USAGE });
      owned.push(result);
      return result;
    };
    const sceneBuffer = buffer('fixture scene uniforms', sceneUniformBytes);
    const shBuffer = buffer('fixture diffuse SH uniforms', diffuseUniformBytes);
    const shadowBuffer = buffer('fixture shadow uniforms', shadowUniformBytes);
    const materialBuffer = buffer('fixture material uniforms', materialUniformBytes);
    const modelBuffer = buffer('fixture model uniforms', modelUniformBytes);
    const readback = device.createBuffer({
      label: 'fixture HDR pixel readback', size: PIXEL_BYTES,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    owned.push(readback);
    const scene = new ArrayBuffer(sceneUniformBytes);
    new Float32Array(scene, 0, 16).set(identity());
    new Float32Array(scene, 64, 4).set([0, 0, 2, 1]);
    new Float32Array(scene, 80, 4).set([0, 0, 1, 100]);
    new Float32Array(scene, 96, 4).set([0, 0, 0, 0]);
    device.queue.writeBuffer(sceneBuffer, 0, scene);
    const shadowData = new Float32Array(24);
    shadowData.set(identity(), 0);
    shadowData.set([0, 0, -1, 0], 16);
    shadowData.set([0, 0, 0, 0], 20);
    device.queue.writeBuffer(shadowBuffer, 0, shadowData);
    const model = new Float32Array(36);
    model.set(identity(), 0);
    model.set(identity(), 16);
    model.set([1, 0, 0, 0], 32);
    device.queue.writeBuffer(modelBuffer, 0, model);
    const vertices = new Float32Array(48);
    const positions = [[-1, -1, 0.5], [3, -1, 0.5], [-1, 3, 0.5]];
    for (let i = 0; i < 3; i += 1) {
      const o = i * 16;
      vertices.set(positions[i]!, o);
      vertices.set([0, 0, 1], o + 3);
      vertices.set([0, 0], o + 6);
      vertices.set([1, 0, 0, 1], o + 8);
      vertices.set([1, 1, 1, 1], o + 12);
    }
    const vertexBuffer = device.createBuffer({
      label: 'fixture fullscreen vertices', size: vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    owned.push(vertexBuffer);
    device.queue.writeBuffer(vertexBuffer, 0, vertices);
    const baseTexture = makeTexture(device, [1, 1, 1, 1], 'fixture white base color');
    const mrTexture = makeTexture(device, [0, 1, 0, 1], 'fixture rough nonmetal material');
    const emissiveTexture = makeTexture(device, [1, 1, 1, 1], 'fixture white emissive');
    const normalTexture = makeTexture(device, [0.5, 0.5, 1, 1], 'fixture tangent normal');
    const occlusionTexture = makeTexture(device, [1, 0, 0, 1], 'fixture glTF AO');
    textures.push(baseTexture, mrTexture, emissiveTexture, normalTexture, occlusionTexture);
    const sampler = device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });
    const sceneBindGroup = device.createBindGroup({ layout: base.scene, entries: [
      { binding: 0, resource: { buffer: sceneBuffer, size: sceneUniformBytes } },
      { binding: 1, resource: { buffer: shBuffer, size: diffuseUniformBytes } },
      { binding: 2, resource: { buffer: shadowBuffer, size: shadowUniformBytes } },
    ] });
    const materialBindGroup = device.createBindGroup({ layout: base.material, entries: [
      { binding: 0, resource: { buffer: materialBuffer, size: materialUniformBytes } },
      { binding: 1, resource: baseTexture.createView() }, { binding: 2, resource: sampler },
      { binding: 3, resource: mrTexture.createView() }, { binding: 4, resource: sampler },
      { binding: 5, resource: emissiveTexture.createView() }, { binding: 6, resource: sampler },
      { binding: 7, resource: normalTexture.createView() }, { binding: 8, resource: sampler },
      { binding: 9, resource: occlusionTexture.createView() }, { binding: 10, resource: sampler },
    ] });
    const modelBindGroup = device.createBindGroup({ layout: base.model, entries: [
      { binding: 0, resource: { buffer: modelBuffer, size: modelUniformBytes } },
    ] });
    const output = device.createTexture({
      label: 'fixture linear viewer output', size: [1, 1, 1], format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const depth = device.createTexture({
      label: 'fixture depth', size: [1, 1, 1], format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    textures.push(output, depth);
    const visibilityTexture = device.createTexture({
      label: 'fixture SSAO visibility', size: [1, 1, 1], format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    textures.push(visibilityTexture);
    const visibilityBindGroup = device.createBindGroup({
      layout: ssao.visibility,
      entries: [{ binding: 0, resource: visibilityTexture.createView() }],
    });
    const shadowMapDepth = device.createTexture({
      label: 'fixture shadow depth input', size: [1, 1, 1], format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    textures.push(shadowMapDepth);
    const shadowCompareSampler = device.createSampler({ compare: 'less-equal', minFilter: 'nearest', magFilter: 'nearest' });
    const shadowedVisibilityBindGroup = device.createBindGroup({
      layout: ssao.shadowedVisibility,
      entries: [
        { binding: 0, resource: shadowMapDepth.createView() },
        { binding: 1, resource: shadowCompareSampler },
        { binding: 2, resource: visibilityTexture.createView() },
      ],
    });
    const coefficient0 = 2 / (0.96 * 0.2820947918);
    const shData = new Float32Array(40);
    shData[0] = coefficient0; shData[1] = coefficient0; shData[2] = coefficient0;
    shData[36] = 1;
    const render = async (
      visibility: number, useIbl: boolean, useShadow: boolean, aoStrength: number,
      materialAo = 1, emissiveStrength = 1,
    ): Promise<number> => {
      device.queue.writeBuffer(shBuffer, 0, shData);
      device.queue.writeBuffer(shBuffer, 144, new Float32Array([useIbl ? 1 : 0, 0, 0, 0]));
      const material = new Float32Array(40);
      material.set([1, 1, 1, 1], 0);
      material.set([emissiveStrength, emissiveStrength, emissiveStrength, 1], 4);
      material.set([0, 1, 0, 0], 8);
      material.set([0, 0.5, aoStrength, 0], 12);
      material.set([1, 0, 0, 0, 0, 1, 0, 0], 16);
      material.set([1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0], 24);
      device.queue.writeBuffer(materialBuffer, 0, material);
      device.queue.writeTexture(
        { texture: visibilityTexture }, new Uint8Array([Math.round(visibility * 255), 0, 0, 255]),
        { bytesPerRow: 4, rowsPerImage: 1 }, { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      device.queue.writeTexture(
        { texture: occlusionTexture }, new Uint8Array([Math.round(materialAo * 255), 0, 0, 255]),
        { bytesPerRow: 4, rowsPerImage: 1 }, { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      const encoder = device.createCommandEncoder({ label: 'AO lighting semantics render/readback' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: output.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      pass.setPipeline(useShadow ? shadowPipeline : directPipeline);
      pass.setBindGroup(0, sceneBindGroup);
      pass.setBindGroup(1, materialBindGroup);
      pass.setBindGroup(2, modelBindGroup);
      if (useShadow) {
        pass.setBindGroup(3, shadowedVisibilityBindGroup);
      } else {
        pass.setBindGroup(3, visibilityBindGroup);
      }
      pass.setVertexBuffer(0, vertexBuffer);
      pass.draw(3);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: output }, { buffer: readback, bytesPerRow: PIXEL_BYTES },
        { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const mapped = new Uint16Array(readback.getMappedRange().slice(0, 8));
      const result = halfToFloat(mapped[0]!);
      readback.unmap();
      return result;
    };

    const ao1 = await render(1, true, false, 1);
    const aoQuarter = await render(0.25, true, false, 1);
    const aoZero = await render(0, true, false, 1);
    const iblDisabledAoZero = await render(0, false, false, 1);
    const iblDisabledAoOne = await render(1, false, false, 1);
    const directOnlyAoZero = await render(0, false, false, 0, 1, 0);
    const directOnlyAoOne = await render(1, false, false, 0, 1, 0);
    const shadowAo = await render(0.25, true, true, 1);
    const productAo = await render(0.5, true, false, 1, 0.6);
    const materialAo = 0.6;
    assertNear(ao1, 7, 'AO=1 total linear radiance');
    assertNear(aoQuarter, 5.5, 'AO=0.25 total linear radiance');
    assertNear(aoZero, 5, 'AO=0 total linear radiance');
    assertNear(iblDisabledAoZero, 5, 'AO leaves direct and emissive invariant with IBL disabled at AO=0');
    assertNear(iblDisabledAoOne, 5, 'AO leaves direct and emissive invariant with IBL disabled at AO=1');
    assertNear(directOnlyAoZero, 4, 'direct-only output at SSAO=0');
    assertNear(directOnlyAoOne, 4, 'direct-only output at SSAO=1');
    assertNear(shadowAo, 3.5, 'shadowed direct plus AO diffuse IBL plus emissive');
    assertNear(productAo, 5.6, 'glTF AO 0.6 times SSAO 0.5 scales diffuse IBL by 0.3');
    return [
      'PASS: production viewer SSAO fragment semantics',
      'linear RGB: visibility 1/0.25/0 => ' + [ao1, aoQuarter, aoZero].map((v) => v.toFixed(4)).join(' / '),
      'shadow + AO => ' + shadowAo.toFixed(4) + '; glTF AO × SSAO (' + materialAo + ' × 0.5) => ' + productAo.toFixed(4),
    ].join('\n');
  } finally {
    for (const texture of textures) { try { texture.destroy(); } catch { /* best effort */ } }
    for (const resource of owned) { try { resource.destroy(); } catch { /* best effort */ } }
    device.destroy();
  }
}
