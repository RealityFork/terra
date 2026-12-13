import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB, type StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { normalizeGltfMaterialParameters } from '../src/terra/materials/pbr.ts';
import { composeTerraViewerIorSpecularClearcoatShader, prepareTerraViewerIorSpecularClearcoatMaterial } from '../src/terra/viewer/materials/viewer-ior-specular-clearcoat-pbr.ts';
import { createGltfIorSpecularClearcoatFixtureGlb } from './terra-viewer-ior-specular-clearcoat-fixture.ts';
import { evaluateIorSpecularClearcoatReference, type IorSpecularClearcoatReferenceInput } from './terra-ior-specular-clearcoat-reference.ts';

interface FixtureCase extends Omit<IorSpecularClearcoatReferenceInput, 'normal' | 'clearcoatNormal' | 'viewDirection' | 'lightPosition' | 'lightRange'> {
  readonly name: string;
  readonly viewDirection?: readonly [number, number, number];
  readonly lightPosition?: readonly [number, number, number];
}

const CASES: readonly FixtureCase[] = [
  {
    name: 'colored dielectric and coat',
    baseColor: [0.7, 0.4, 0.2],
    metallic: 0.15,
    roughness: 0.45,
    ior: 1.8,
    specularFactor: 0.6,
    specularColorFactor: [0.8, 0.35, 0.95],
    clearcoatFactor: 0.72,
    clearcoatRoughnessFactor: 0.28,
  },
  {
    name: 'low F0, mixed metal, rough coat',
    baseColor: [0.24, 0.62, 0.38],
    metallic: 0.55,
    roughness: 0.62,
    ior: 1.33,
    specularFactor: 0.15,
    specularColorFactor: [0.2, 0.8, 0.4],
    clearcoatFactor: 0.25,
    clearcoatRoughnessFactor: 0.65,
  },
  {
    name: 'high IOR and smooth coat',
    baseColor: [0.82, 0.36, 0.12],
    metallic: 0,
    roughness: 0.25,
    ior: 2.42,
    specularFactor: 1,
    specularColorFactor: [1, 0.5, 0.25],
    clearcoatFactor: 0.95,
    clearcoatRoughnessFactor: 0.1,
  },
  {
    name: 'grazing pure metal with low specular factor',
    baseColor: [0.48, 0.22, 0.81],
    metallic: 1,
    roughness: 0.38,
    ior: 1.5,
    specularFactor: 0.1,
    specularColorFactor: [0.15, 0.7, 0.3],
    clearcoatFactor: 0.4,
    clearcoatRoughnessFactor: 0.32,
    viewDirection: [0.984807753, 0, 0.173648178],
    lightPosition: [-1.969615506, 0, 0.347296356],
  },
  {
    name: 'grazing pure metal with full specular factor',
    baseColor: [0.48, 0.22, 0.81],
    metallic: 1,
    roughness: 0.38,
    ior: 1.5,
    specularFactor: 1,
    specularColorFactor: [0.15, 0.7, 0.3],
    clearcoatFactor: 0.4,
    clearcoatRoughnessFactor: 0.32,
    viewDirection: [0.984807753, 0, 0.173648178],
    lightPosition: [-1.969615506, 0, 0.347296356],
  },
];

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(bin.byteLength);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(bin, binOffset + 8);
  return bytes;
}

/** Builds one self-contained GLB with the three required material extensions and three rows. */
export function createTerraIorSpecularClearcoatGpuGlb(): Uint8Array {
  const source = parseGLB(createGltfIorSpecularClearcoatFixtureGlb());
  if (!source.bin) throw new Error('combined source fixture must contain a BIN chunk');
  const document = structuredClone(source.json) as Record<string, any>;
  const original = structuredClone(document.materials[0]) as Record<string, any>;
  const primitive = structuredClone(document.meshes[0].primitives[0]) as Record<string, any>;
  document.materials = CASES.map((entry, index) => {
    const material = structuredClone(original);
    material.name = '208-byte IOR specular clearcoat case ' + index + ': ' + entry.name;
    material.alphaMode = 'OPAQUE';
    material.doubleSided = false;
    material.pbrMetallicRoughness = {
      baseColorFactor: [...entry.baseColor, 1],
      metallicFactor: entry.metallic,
      roughnessFactor: entry.roughness,
    };
    material.emissiveFactor = [0, 0, 0];
    material.extensions.KHR_materials_ior.ior = entry.ior;
    material.extensions.KHR_materials_specular.specularFactor = entry.specularFactor;
    material.extensions.KHR_materials_specular.specularColorFactor = [...entry.specularColorFactor];
    material.extensions.KHR_materials_clearcoat.clearcoatFactor = entry.clearcoatFactor;
    material.extensions.KHR_materials_clearcoat.clearcoatRoughnessFactor = entry.clearcoatRoughnessFactor;
    return material;
  });
  document.meshes[0].primitives = CASES.map((_entry, material) => ({ ...structuredClone(primitive), material }));
  document.extensionsUsed = [
    'KHR_materials_ior',
    'KHR_materials_specular',
    'KHR_materials_clearcoat',
  ];
  document.extensionsRequired = [...document.extensionsUsed];
  return packGlb(document, source.bin);
}

function identity4(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

function packBaseMaterial160(scene: StaticSceneGLB, materialIndex: number): Float32Array {
  const material = scene.materials[materialIndex];
  if (!material) throw new Error('GLB parser omitted material ' + materialIndex);
  const normalized = normalizeGltfMaterialParameters({
    pbrMetallicRoughness: {
      baseColorFactor: Array.from(material.baseColorFactor),
      metallicFactor: material.metallicFactor,
      roughnessFactor: material.roughnessFactor,
    },
    emissiveFactor: Array.from(material.emissiveFactor),
    alphaMode: material.alphaMode,
    alphaCutoff: material.alphaCutoff,
    doubleSided: material.doubleSided,
  });
  const row = new Float32Array(40);
  row.set(normalized.pbrMetallicRoughness.baseColorFactor, 0);
  row.set([...normalized.emissiveFactor, 1], 4);
  row.set([
    normalized.pbrMetallicRoughness.metallicFactor,
    normalized.pbrMetallicRoughness.roughnessFactor,
    normalized.doubleSided ? 1 : 0,
    1,
  ], 8);
  row.set([0, normalized.alphaCutoff, 1, 0], 12);
  for (const offset of [16, 24, 32]) row.set([1, 0, 0, 0, 0, 1, 0, 0], offset);
  return row;
}

function packVertexBuffer(scene: StaticSceneGLB): { readonly values: Float32Array; readonly indices: Uint32Array } {
  const primitive = scene.primitives[0];
  if (!primitive) throw new Error('GLB did not produce a selected primitive');
  const vertexCount = primitive.positions.length / 3;
  const normals = primitive.normals;
  const uv = primitive.attributes.TEXCOORD_0?.values;
  const tangent = primitive.attributes.TANGENT?.values;
  const colors = primitive.attributes.COLOR_0?.values;
  const values = new Float32Array(vertexCount * 16);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const target = vertex * 16;
    values.set(primitive.positions.subarray(vertex * 3, vertex * 3 + 3), target);
    if (normals) values.set(normals.subarray(vertex * 3, vertex * 3 + 3), target + 3);
    else values.set([0, 0, 1], target + 3); // source fixture is planar; use its geometric +Z normal
    if (uv && uv.length >= vertex * 2 + 2) values.set(uv.subarray(vertex * 2, vertex * 2 + 2), target + 6);
    if (tangent && tangent.length >= vertex * 4 + 4) values.set(tangent.subarray(vertex * 4, vertex * 4 + 4), target + 8);
    else values.set([1, 0, 0, 1], target + 8);
    if (colors && colors.length >= vertex * 4 + 4) values.set(colors.subarray(vertex * 4, vertex * 4 + 4), target + 12);
    else values.set([1, 1, 1, 1], target + 12);
  }
  return { values, indices: primitive.indices };
}

function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function close(actual: number, expected: number, label: string): void {
  const tolerance = 0.0025 + Math.abs(expected) * 0.008;
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    throw new Error(label + ': GPU=' + actual + ', reference=' + expected + ', tolerance=' + tolerance);
  }
}

async function compilationErrors(module: GPUShaderModule): Promise<void> {
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((message) => message.type === 'error');
  if (errors.length > 0) {
    throw new Error(errors.map((message) => 'WGSL line ' + message.lineNum + ': ' + message.message).join('\n'));
  }
}

export async function runTerraIorSpecularClearcoatGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const ownedBuffers: GPUBuffer[] = [];
  const ownedTextures: GPUTexture[] = [];
  try {
    const glb = createTerraIorSpecularClearcoatGpuGlb();
    const parsedGlb = parseGLB(glb);
    const document = parsedGlb.json as Record<string, any>;
    if (!parsedGlb.bin) throw new Error('fixture GLB has no binary payload');
    const imported = parseStaticSceneGLB(glb, undefined, { iorSpecularClearcoatHandling: 'external' });
    if (imported.primitives.length !== CASES.length) throw new Error('expected three imported GLB primitives');
    const materials = CASES.map((_entry, index) =>
      prepareTerraViewerIorSpecularClearcoatMaterial(document, index, packBaseMaterial160(imported, index)));
    const geometry = packVertexBuffer(imported);

    const module = device.createShaderModule({
      label: 'Terra production-compatible 208-byte IOR/specular/clearcoat shader',
      code: composeTerraViewerIorSpecularClearcoatShader(),
    });
    await compilationErrors(module);

    const sceneLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 112 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
    ] });
    const materialLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 208 } },
      ...[1, 3, 5, 7, 9].map((binding) => ({
        binding, visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'float' as const, viewDimension: '2d' as const },
      })),
      ...[2, 4, 6, 8, 10].map((binding) => ({
        binding, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' as const },
      })),
    ] });
    const modelLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 144 } },
    ] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, materialLayout, modelLayout] });

    device.pushErrorScope('validation');
    const pipeline = device.createRenderPipeline({
      label: 'Terra direct PBR 208-byte experiment',
      layout: pipelineLayout,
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
    });
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('208-byte pipeline validation failed: ' + pipelineError.message);

    const makeBuffer = (label: string, data: Float32Array | Uint32Array, usage: GPUBufferUsageFlags): GPUBuffer => {
      const buffer = device.createBuffer({ label, size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
      ownedBuffers.push(buffer);
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };
    const sceneValues = new Float32Array(28);
    sceneValues.set(identity4(), 0);
    sceneValues.set([0, 0, 2, 1], 16);
    const lightRadiance = [8, 6, 4] as const;
    sceneValues.set([0.4, 0, 2, 10], 20);
    sceneValues.set([...lightRadiance, 1], 24);
    const sceneBuffer = makeBuffer('208-byte fixture scene', sceneValues, GPUBufferUsage.UNIFORM);
    const shBuffer = makeBuffer('disabled diffuse SH', new Float32Array(40), GPUBufferUsage.UNIFORM);
    const materialBuffer = device.createBuffer({
      label: '208-byte IOR/specular/clearcoat material',
      size: 208,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    ownedBuffers.push(materialBuffer);
    const modelValues = new Float32Array(36);
    modelValues.set(identity4(), 0);
    modelValues.set(identity4(), 16);
    modelValues.set([1, 0, 0, 0], 32);
    const modelBuffer = makeBuffer('208-byte fixture model', modelValues, GPUBufferUsage.UNIFORM);
    const vertexBuffer = makeBuffer('actual GLB packed primitive vertices', geometry.values, GPUBufferUsage.VERTEX);
    const indexBuffer = makeBuffer('actual GLB triangle-list indices', geometry.indices, GPUBufferUsage.INDEX);

    const fallbackTextures = Array.from({ length: 5 }, (_entry, index) => {
      const texture = device.createTexture({
        label: '208-byte material neutral texture ' + index,
        size: [1, 1, 1],
        format: index === 0 || index === 2 ? 'rgba8unorm-srgb' : 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      ownedTextures.push(texture);
      const pixel = index === 3 ? [128, 128, 255, 255] : [255, 255, 255, 255];
      device.queue.writeTexture({ texture }, new Uint8Array(pixel), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
      return texture;
    });
    const samplers = Array.from({ length: 5 }, () => device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' }));
    const materialGroup = device.createBindGroup({
      layout: materialLayout,
      entries: [
        { binding: 0, resource: { buffer: materialBuffer } },
        ...fallbackTextures.flatMap((texture, index) => [
          { binding: 1 + index * 2, resource: texture.createView() },
          { binding: 2 + index * 2, resource: samplers[index]! },
        ]),
      ],
    });
    const sceneGroup = device.createBindGroup({
      layout: sceneLayout,
      entries: [{ binding: 0, resource: { buffer: sceneBuffer } }, { binding: 1, resource: { buffer: shBuffer } }],
    });
    const modelGroup = device.createBindGroup({ layout: modelLayout, entries: [{ binding: 0, resource: { buffer: modelBuffer } }] });
    const output = device.createTexture({
      label: '208-byte one pixel readback target',
      size: [1, 1, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    ownedTextures.push(output);
    const readback = device.createBuffer({ label: '208-byte half-float readback', size: 256, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    ownedBuffers.push(readback);

    const results: string[] = [];
    const gpuRgbResults: number[][] = [];
    for (let index = 0; index < CASES.length; index += 1) {
      const entry = CASES[index]!;
      const row = materials[index]!;
      const primitive = imported.primitives[index]!;
      const viewDirection = entry.viewDirection ?? [0, 0, 1];
      const cameraPosition = viewDirection.map((component) => component * 2);
      const lightPosition = entry.lightPosition ?? [0.4, 0, 2];
      sceneValues.set([...cameraPosition, 1], 16);
      sceneValues.set([...lightPosition, 10], 20);
      device.queue.writeBuffer(sceneBuffer, 0, sceneValues);
      device.queue.writeBuffer(materialBuffer, 0, row.values);
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: output.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, sceneGroup);
      pass.setBindGroup(1, materialGroup);
      pass.setBindGroup(2, modelGroup);
      pass.setVertexBuffer(0, vertexBuffer);
      pass.setIndexBuffer(indexBuffer, 'uint32');
      pass.drawIndexed(primitive.indices.length);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: output },
        { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
        [1, 1, 1],
      );
      device.queue.submit([encoder.finish()]);
      const drawError = await device.popErrorScope();
      if (drawError) throw new Error('208-byte draw validation failed: ' + drawError.message);
      await readback.mapAsync(GPUMapMode.READ);
      const view = new DataView(readback.getMappedRange());
      const gpu = [0, 1, 2, 3].map((channel) => halfToFloat(view.getUint16(channel * 2, true)));
      readback.unmap();

      const referenceInput: IorSpecularClearcoatReferenceInput = {
        ...entry,
        normal: [128 / 255 * 2 - 1, 128 / 255 * 2 - 1, 1],
        clearcoatNormal: [0, 0, 1],
        viewDirection,
        lightPosition,
        lightRadiance,
        lightRange: 10,
      };
      const reference = evaluateIorSpecularClearcoatReference(referenceInput);
      for (let channel = 0; channel < 3; channel += 1) {
        close(gpu[channel]!, reference[channel]!, entry.name + ' pixel channel ' + channel);
      }
      close(gpu[3]!, 1, entry.name + ' opaque alpha');
      gpuRgbResults.push(gpu.slice(0, 3));
      results.push(entry.name + ' [' + gpu.map((value) => value.toFixed(5)).join(', ') + ']');
    }
    const lowSpecMetal = gpuRgbResults[CASES.length - 2]!;
    const highSpecMetal = gpuRgbResults[CASES.length - 1]!;
    for (let channel = 0; channel < 3; channel += 1) {
      close(lowSpecMetal[channel]!, highSpecMetal[channel]!, 'grazing metallic Fresnel invariance channel ' + channel);
    }
    return 'PASS: composed production WGSL 208B pipeline matched independent GLB-derived direct reference on ' + results.join('; ');
  } finally {
    for (const buffer of ownedBuffers) { try { buffer.destroy(); } catch { /* device loss */ } }
    for (const texture of ownedTextures) { try { texture.destroy(); } catch { /* device loss */ } }
    device.destroy();
  }
}
