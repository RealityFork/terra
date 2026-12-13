import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import {
  createGltfPbrMaterialTextureSet,
  resolveGltfPbrEffectiveTextureParameters,
} from '../src/terra/gltf/materials/gltf-pbr-texture-gpu.ts';
import { buildGltfPbrTextureGlb } from './terra-gltf-pbr-texture-fixture.ts';

const resultElement = document.querySelector<HTMLElement>('#result');
const MR_PIXEL = [51, 102, 179, 255] as const;
const NORMAL_PIXEL = [128, 191, 255, 255] as const;
const OCCLUSION_PIXEL = [51, 255, 255, 255] as const;

function halfToFloat(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function assertClose(actual: number, expected: number, label: string): void {
  const tolerance = 0.002;
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    throw new Error(label + ': GPU=' + actual + ', CPU=' + expected + ', tolerance=' + tolerance);
  }
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let resolution: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  let textureSet: Awaited<ReturnType<typeof createGltfPbrMaterialTextureSet>> | undefined;
  const resources: Array<{ destroy(): void }> = [];
  try {
    const glbBytes = buildGltfPbrTextureGlb();
    const parsed = parseGLB(glbBytes);
    const staticMesh = parseStaticGLB(glbBytes, { textureHandling: 'external' });
    if (!parsed.bin) throw new Error('Generated PBR texture GLB has no BIN chunk');
    const primitive = staticMesh.primitives[0];
    if (!primitive) throw new Error('Generated GLB has no static primitive');
    const descriptors = resolveGltfMaterialDescriptors(parsed.json, 3);
    const material = descriptors.materials[0];
    if (!material) throw new Error('Generated GLB has no material descriptor');
    resolution = await resolveGltfTextureImages(
      parsed.json as unknown as Parameters<typeof resolveGltfTextureImages>[0],
      [parsed.bin],
      {
        maxImageBytes: 4096,
        maxTotalPixels: 3,
        createImageBitmap: (blob) => createImageBitmap(blob, {
          colorSpaceConversion: 'none',
          premultiplyAlpha: 'none',
        }),
      },
    );
    textureSet = await createGltfPbrMaterialTextureSet(device, material, resolution, {
      primitive,
      maxTextureBytes: 12,
    });
    if (!textureSet.metallicRoughness || !textureSet.normal || !textureSet.occlusion) {
      throw new Error('GLB did not produce all three material texture slots');
    }
    if (textureSet.metallicRoughness.binding.texture.format !== 'rgba8unorm' ||
        textureSet.normal.binding.texture.format !== 'rgba8unorm' ||
        textureSet.occlusion.binding.texture.format !== 'rgba8unorm') {
      throw new Error('MR/normal/occlusion texture upload must use linear rgba8unorm views');
    }

    const uniform = new Float32Array([
      Math.fround(material.parameters.pbrMetallicRoughness.metallicFactor),
      Math.fround(material.parameters.pbrMetallicRoughness.roughnessFactor),
      Math.fround(textureSet.normal.scale),
      Math.fround(textureSet.occlusion.strength),
    ]);
    const uniformBuffer = device.createBuffer({
      label: 'PBR data texture fixture factors',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    resources.push(uniformBuffer);
    device.queue.writeBuffer(uniformBuffer, 0, uniform);

    const shader = device.createShaderModule({
      label: 'glTF MR-normal-occlusion adapter sample shader',
      code: `
struct Material {
  metallicFactor: f32,
  roughnessFactor: f32,
  normalScale: f32,
  occlusionStrength: f32,
}
@group(0) @binding(0) var<uniform> material: Material;
@group(0) @binding(1) var mrTexture: texture_2d<f32>;
@group(0) @binding(2) var mrSampler: sampler;
@group(0) @binding(3) var normalTexture: texture_2d<f32>;
@group(0) @binding(4) var normalSampler: sampler;
@group(0) @binding(5) var occlusionTexture: texture_2d<f32>;
@group(0) @binding(6) var occlusionSampler: sampler;

struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
}
@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOut {
  let p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  var out: VertexOut;
  out.position = vec4<f32>(p[index], 0.0, 1.0);
  out.uv = vec2<f32>(0.5, 0.5);
  return out;
}
@fragment fn fragmentMain(input: VertexOut) -> @location(0) vec4<f32> {
  let mr = textureSample(mrTexture, mrSampler, input.uv);
  let normalSample = textureSample(normalTexture, normalSampler, input.uv).rgb;
  let decoded = normalSample * 2.0 - vec3<f32>(1.0);
  let scaled = vec3<f32>(decoded.x * material.normalScale, decoded.y * material.normalScale, decoded.z);
  let tangentNormal = normalize(scaled);
  let occ = textureSample(occlusionTexture, occlusionSampler, input.uv).r;
  let occlusion = 1.0 + material.occlusionStrength * (occ - 1.0);
  if (input.position.x < 1.0) {
    return vec4<f32>(material.metallicFactor * mr.b, material.roughnessFactor * mr.g, occlusion, tangentNormal.x);
  }
  return vec4<f32>(tangentNormal.y, tangentNormal.z, 0.0, 1.0);
}
`,
    });
    const compilation = await shader.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new Error('PBR texture WGSL compilation failed: ' +
        shaderErrors.map((entry) => 'line ' + entry.lineNum + ': ' + entry.message).join('; '));
    }

    const bgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 16 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ] });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    device.pushErrorScope('validation');
    let pipeline: GPURenderPipeline;
    try {
      pipeline = device.createRenderPipeline({
        label: 'PBR data texture readback fixture',
        layout,
        vertex: { module: shader, entryPoint: 'vertexMain' },
        fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list' },
      });
    } catch (error) {
      const validation = await device.popErrorScope();
      throw new Error('PBR data texture pipeline failed: ' +
        (validation?.message ?? (error instanceof Error ? error.message : String(error))));
    }
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('PBR data texture pipeline validation failed: ' + pipelineError.message);

    const bindGroup = device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: textureSet.metallicRoughness.binding.texture.view },
        { binding: 2, resource: textureSet.metallicRoughness.binding.texture.sampler },
        { binding: 3, resource: textureSet.normal.binding.texture.view },
        { binding: 4, resource: textureSet.normal.binding.texture.sampler },
        { binding: 5, resource: textureSet.occlusion.binding.texture.view },
        { binding: 6, resource: textureSet.occlusion.binding.texture.sampler },
      ],
    });
    const outputTexture = device.createTexture({
      label: 'PBR data texture result',
      size: { width: 2, height: 1, depthOrArrayLayers: 1 },
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    resources.push(outputTexture);
    const readback = device.createBuffer({
      label: 'PBR data texture readback',
      size: 256,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    resources.push(readback);

    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder({ label: 'PBR data texture sampling' });
    const pass = encoder.beginRenderPass({ colorAttachments: [{
      view: outputTexture.createView(),
      loadOp: 'clear',
      storeOp: 'store',
      clearValue: { r: 0, g: 0, b: 0, a: 0 },
    }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
    encoder.copyTextureToBuffer(
      { texture: outputTexture },
      { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
      { width: 2, height: 1, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    const frameError = await device.popErrorScope();
    if (frameError) throw new Error('PBR texture sample dispatch failed: ' + frameError.message);

    await readback.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(readback.getMappedRange().slice(0));
    const view = new DataView(bytes.buffer);
    const actual = Array.from({ length: 8 }, (_, index) => halfToFloat(view.getUint16(index * 2, true)));
    readback.unmap();
    const cpu = resolveGltfPbrEffectiveTextureParameters(material, {
      metallicRoughnessRgb: [MR_PIXEL[0] / 255, MR_PIXEL[1] / 255, MR_PIXEL[2] / 255],
      normalRgb: [NORMAL_PIXEL[0] / 255, NORMAL_PIXEL[1] / 255, NORMAL_PIXEL[2] / 255],
      occlusionR: OCCLUSION_PIXEL[0] / 255,
    });
    if (!cpu.tangentNormal || cpu.metallic === null || cpu.roughness === null || cpu.occlusion === null) {
      throw new Error('CPU sample oracle returned incomplete material values');
    }
    assertClose(actual[0]!, cpu.metallic, 'metallic from MR blue');
    assertClose(actual[1]!, cpu.roughness, 'roughness from MR green');
    assertClose(actual[2]!, cpu.occlusion, 'occlusion from red and strength');
    assertClose(actual[3]!, cpu.tangentNormal[0], 'tangent normal x');
    assertClose(actual[4]!, cpu.tangentNormal[1], 'tangent normal y');
    assertClose(actual[5]!, cpu.tangentNormal[2], 'tangent normal z');
    assertClose(actual[6]!, 0, 'reserved output channel');
    assertClose(actual[7]!, 1, 'second output alpha');

    resultElement!.textContent =
      'PASS: actual GLB descriptors and decoded PNGs uploaded as three linear textures with independent glTF samplers. ' +
      'GPU metallic(B)=' + actual[0]!.toFixed(5) +
      ', roughness(G)=' + actual[1]!.toFixed(5) +
      ', tangent normal RGB/scale=' + actual.slice(3, 6).map((value) => value.toFixed(5)).join(',') +
      ', occlusion(R,strength)=' + actual[2]!.toFixed(5) + '. CPU oracle matched within 0.002. Standalone adapter only.';
    resultElement!.dataset.state = 'pass';
  } finally {
    await textureSet?.dispose();
    resolution?.dispose();
    for (const resource of resources) resource.destroy();
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  if (resultElement) {
    resultElement.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    resultElement.dataset.state = 'fail';
  }
});
