import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { evaluateTerraGltfClearcoatDirect } from '../src/terra/gltf/materials/gltf-clearcoat.ts';
import {
  assertTerraViewerClearcoatPbrContext,
  composeTerraViewerClearcoatPbrShader,
  prepareTerraViewerClearcoatPbrMaterial,
} from '../src/terra/viewer/materials/viewer-clearcoat-pbr.ts';

function buildClearcoatGlb(): Uint8Array {
  const positions = new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]);
  const bin = new Uint8Array(positions.buffer.slice(0));
  const json = {
    asset: { version: '2.0', generator: 'Terra clearcoat production PBR fixture' },
    extensionsUsed: [KHR_MATERIALS_CLEARCOAT],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: bin.byteLength }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-1, -1, 0], max: [3, 3, 0] }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
    materials: [{
      pbrMetallicRoughness: { baseColorFactor: [0.7, 0.4, 0.2, 1], metallicFactor: 0.15, roughnessFactor: 0.45 },
      emissiveFactor: [0.05, 0.03, 0.01],
      alphaMode: 'OPAQUE',
      extensions: { [KHR_MATERIALS_CLEARCOAT]: { clearcoatFactor: 0.68, clearcoatRoughnessFactor: 0.35 } },
    }],
  };
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = Math.ceil(encoded.byteLength / 4) * 4;
  const binLength = Math.ceil(bin.byteLength / 4) * 4;
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const output = new Uint8Array(total);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true); view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonLength); output.set(encoded, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true); view.setUint32(binHeader + 4, 0x004e4942, true);
  output.set(bin, binHeader + 8);
  return output;
}

function identityRows(): number[] {
  return [1, 0, 0, 0, 0, 1, 0, 0];
}
function baseMaterial160(): Float32Array {
  return new Float32Array([
    0.7, 0.4, 0.2, 1,
    0.05, 0.03, 0.01, 1,
    0.15, 0.45, 0, 1,
    0, 0.5, 1, 0,
    ...identityRows(), ...identityRows(), ...identityRows(),
  ]);
}
function identity4(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
function halfFloatToNumber(value: number): number {
  const sign = value & 0x8000 ? -1 : 1;
  const exponent = value >>> 10 & 31;
  const fraction = value & 1023;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}
function close(actual: number, expected: number, label: string): void {
  const tolerance = 0.004 + Math.abs(expected) * 0.006;
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    throw new Error(label + ': GPU=' + actual + ', CPU=' + expected + ', tolerance=' + tolerance);
  }
}
function normalize(v: number[]): number[] {
  const length = Math.hypot(v[0]!, v[1]!, v[2]!);
  return v.map((x) => x / length);
}
function pbrDirect(base: number[], n: number[], v: number[], l: number[], radiance: number[], distance: number, range: number): number[] {
  const h = normalize([v[0]! + l[0]!, v[1]! + l[1]!, v[2]! + l[2]!]);
  const noV = Math.max(0, n[0]! * v[0]! + n[1]! * v[1]! + n[2]! * v[2]!);
  const noL = Math.max(0, n[0]! * l[0]! + n[1]! * l[1]! + n[2]! * l[2]!);
  const noH = Math.max(0, Math.min(1, n[0]! * h[0]! + n[1]! * h[1]! + n[2]! * h[2]!));
  const voH = Math.max(0, Math.min(1, v[0]! * h[0]! + v[1]! * h[1]! + v[2]! * h[2]!));
  const metallic = 0.15, roughness = 0.45, alpha = Math.max(roughness * roughness, 0.0025);
  const alpha2 = alpha * alpha;
  const denomBase = (1 - noH) * (1 + noH) + noH * noH * alpha2;
  const D = alpha2 / (Math.PI * denomBase * denomBase);
  const viewTerm = noL * Math.sqrt(Math.max(noV * noV * (1 - alpha2) + alpha2, 0));
  const lightTerm = noV * Math.sqrt(Math.max(noL * noL * (1 - alpha2) + alpha2, 0));
  const visibility = 0.5 / Math.max(viewTerm + lightTerm, 1e-6);
  const f0 = base.map((x) => 0.04 * (1 - metallic) + x * metallic);
  const fresnelFactor = Math.pow(1 - voH, 5);
  const F = f0.map((x) => x + (1 - x) * fresnelFactor);
  const diffuse = base.map((x, i) => (1 - F[i]!) * (1 - metallic) * x / Math.PI);
  const specular = F.map((x) => D * visibility * x);
  const ratio = distance / range;
  const fadeBase = Math.max(1 - ratio ** 4, 0);
  const attenuation = fadeBase * fadeBase / Math.max(distance * distance, 1e-4) * noL;
  return radiance.map((x, i) => (diffuse[i]! + specular[i]!) * x * attenuation);
}
function assertCompilation(module: GPUShaderModule): Promise<void> {
  return module.getCompilationInfo().then((info) => {
    const errors = info.messages.filter((message) => message.type === 'error');
    if (errors.length) throw new Error(errors.map((message) => 'line ' + message.lineNum + ': ' + message.message).join('\n'));
  });
}
export async function runTerraViewerClearcoatPbrGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const ownedBuffers: GPUBuffer[] = [];
  const ownedTextures: GPUTexture[] = [];
  try {
    const glb = parseGLB(buildClearcoatGlb());
    assertTerraViewerClearcoatPbrContext({
      alphaMode: 'OPAQUE', baseMaterialAbi: 'viewer-pbr-160', renderPath: 'direct',
      lightingPath: 'single-punctual', punctualLightCount: 1, shadowPath: 'none', deformed: false,
      lodEnabled: false, uv1Material: false, hasUnlitMaterial: false,
    });
    const material = prepareTerraViewerClearcoatPbrMaterial(glb.json, 0, baseMaterial160());
    const shader = device.createShaderModule({ label: 'production direct PBR with clearcoat layer', code: composeTerraViewerClearcoatPbrShader() });
    await assertCompilation(shader);

    const sceneLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 112 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
    ] });
    const materialLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 176 } },
      ...[1, 3, 5, 7, 9].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' as const, viewDimension: '2d' as const } })),
      ...[2, 4, 6, 8, 10].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' as const } })),
    ] });
    const modelLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 144 } },
    ] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, materialLayout, modelLayout] });
    device.pushErrorScope('validation');
    const pipeline = device.createRenderPipeline({
      label: 'clearcoat standalone production PBR pipeline',
      layout: pipelineLayout,
      vertex: { module: shader, entryPoint: 'vertexMain', buffers: [{
        arrayStride: 64, attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x2' },
          { shaderLocation: 3, offset: 32, format: 'float32x4' },
          { shaderLocation: 4, offset: 48, format: 'float32x4' },
        ],
      }] },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list' },
    });
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('PBR clearcoat pipeline rejected: ' + pipelineError.message);

    const makeBuffer = (label: string, values: Float32Array, usage: GPUBufferUsageFlags) => {
      const buffer = device.createBuffer({ label, size: values.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
      ownedBuffers.push(buffer);
      device.queue.writeBuffer(buffer, 0, values);
      return buffer;
    };
    const scene = new Float32Array(28);
    scene.set(identity4(), 0);
    scene.set([0, 0, 2, 1], 16);
    const lightPosition = [0.4, 0, 2];
    scene.set([...lightPosition, 10], 20);
    const lightRadiance = [8, 6, 4];
    scene.set([...lightRadiance, 1], 24);
    const sh = new Float32Array(40); // SH coefficients and controls: IBL stays disabled in this direct-only subset.
    const sceneBuffer = makeBuffer('clearcoat scene uniforms', scene, GPUBufferUsage.UNIFORM);
    const shBuffer = makeBuffer('clearcoat disabled diffuse SH', sh, GPUBufferUsage.UNIFORM);
    const materialBuffer = makeBuffer('176-byte clearcoat PBR material', material.values, GPUBufferUsage.UNIFORM);
    const modelValues = new Float32Array(36);
    modelValues.set(identity4(), 0); modelValues.set(identity4(), 16); modelValues.set([1, 0, 0, 0], 32);
    const modelBuffer = makeBuffer('clearcoat model uniforms', modelValues, GPUBufferUsage.UNIFORM);
    const gpuTextures = Array.from({ length: 5 }, (_, index) => {
      const texture = device.createTexture({
        label: 'clearcoat production shader neutral texture ' + index,
        size: [1, 1, 1], format: index === 0 || index === 2 ? 'rgba8unorm-srgb' : 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      ownedTextures.push(texture);
      const pixel = index === 7 ? [128, 128, 255, 255] : [255, 255, 255, 255];
      device.queue.writeTexture({ texture }, new Uint8Array(pixel), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
      return texture;
    });
    // Normal texture uses index 3; replace the neutral slot with a tangent-space +Z texel.
    device.queue.writeTexture({ texture: gpuTextures[3]! }, new Uint8Array([128, 128, 255, 255]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
    const samplers = Array.from({ length: 5 }, () => device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' }));
    const group0 = device.createBindGroup({ layout: sceneLayout, entries: [
      { binding: 0, resource: { buffer: sceneBuffer } }, { binding: 1, resource: { buffer: shBuffer } },
    ] });
    const group1 = device.createBindGroup({ layout: materialLayout, entries: [
      { binding: 0, resource: { buffer: materialBuffer } },
      ...gpuTextures.flatMap((texture, index) => [
        { binding: 1 + index * 2, resource: texture.createView() },
        { binding: 2 + index * 2, resource: samplers[index]! },
      ]),
    ] });
    const group2 = device.createBindGroup({ layout: modelLayout, entries: [{ binding: 0, resource: { buffer: modelBuffer } }] });

    const vertices = new Float32Array([
      -1, -1, 0,  0, 0, 1,  0, 0,  1, 0, 0, 1,  1, 1, 1, 1,
       3, -1, 0,  0, 0, 1,  1, 0,  1, 0, 0, 1,  1, 1, 1, 1,
      -1,  3, 0,  0, 0, 1,  0, 1,  1, 0, 0, 1,  1, 1, 1, 1,
    ]);
    const vertexBuffer = makeBuffer('GLB clearcoat fixture triangle packed for viewer PBR', vertices, GPUBufferUsage.VERTEX);
    const output = device.createTexture({ size: [1, 1, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    ownedTextures.push(output);
    const readback = device.createBuffer({ size: 256, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    ownedBuffers.push(readback);

    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: output.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }] });
    pass.setPipeline(pipeline); pass.setBindGroup(0, group0); pass.setBindGroup(1, group1); pass.setBindGroup(2, group2);
    pass.setVertexBuffer(0, vertexBuffer); pass.draw(3); pass.end();
    encoder.copyTextureToBuffer({ texture: output }, { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 }, [1, 1, 1]);
    device.queue.submit([encoder.finish()]);
    const drawError = await device.popErrorScope();
    if (drawError) throw new Error('Clearcoat PBR draw rejected: ' + drawError.message);
    await readback.mapAsync(GPUMapMode.READ);
    const view = new DataView(readback.getMappedRange());
    const gpu = [0, 1, 2].map((i) => halfFloatToNumber(view.getUint16(i * 2, true)));

    const v = [0, 0, 1], geometricNormal = [0, 0, 1], toLight = lightPosition;
    const sampledNormal = normalize([128 / 255 * 2 - 1, 128 / 255 * 2 - 1, 1]);
    const distance = Math.hypot(...toLight), l = normalize(toLight);
    const base = [0.7, 0.4, 0.2];
    const baseRadiance = pbrDirect(base, sampledNormal, v, l, lightRadiance, distance, 10);
    const fadeBase = Math.max(1 - (distance / 10) ** 4, 0);
    const incident = lightRadiance.map((value) => value * fadeBase * fadeBase / Math.max(distance * distance, 1e-4));
    const expected = evaluateTerraGltfClearcoatDirect({
      baseLayerRadiance: baseRadiance as [number, number, number],
      emissiveRadiance: [0.05, 0.03, 0.01],
      incidentRadiance: incident as [number, number, number],
      clearcoatFactor: 0.68,
      clearcoatRoughnessFactor: 0.35,
      clearcoatNormal: geometricNormal as [number, number, number],
      viewDirection: v as [number, number, number],
      lightDirection: l as [number, number, number],
    }).radiance;
    gpu.forEach((value, index) => close(value, expected[index]!, 'production pixel channel ' + index));
    readback.unmap();
    return 'PASS: actual GLB material produced production PBR clearcoat pixel [' +
      gpu.map((value) => value.toFixed(5)).join(', ') + '], CPU layered oracle [' +
      expected.map((value) => value.toFixed(5)).join(', ') + '].';
  } finally {
    for (const buffer of ownedBuffers) { try { buffer.destroy(); } catch { /* device lost */ } }
    for (const texture of ownedTextures) { try { texture.destroy(); } catch { /* device lost */ } }
    device.destroy();
  }
}
