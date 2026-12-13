import { parseStaticSceneGLB, type StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { createTerraPatchGiGlbGpuFrameCoordinator } from '../src/terra/gi/patch/patch-gi-glb-gpu-frame-coordinator.ts';
import {
  createTerraPatchGiPbrMultiLightSdrShader,
  submitTerraPatchGiPbrBridgeFrame,
  validateTerraPatchGiPbrBridgeLimits,
  type TerraPatchGiPbrBridgeFrame,
} from '../src/terra/gi/patch/patch-gi-pbr-bridge.ts';
import { type TerraPatchGiPbrRasterDraw } from '../src/terra/gi/patch/patch-gi-pbr-raster.ts';
import { determinant3x3, inverseTranspose3x3 } from '../src/terra/geometry/normal-transform.ts';

const WIDTH = 96;
const HEIGHT = 96;
const SCENE_BYTES = 112;
const SH_BYTES = 160;
const MATERIAL_BYTES = 160;
const MODEL_BYTES = 144;

function normalize3(v: readonly number[]): [number, number, number] {
  const length = Math.hypot(v[0]!, v[1]!, v[2]!);
  if (!(length > 1e-10) || !Number.isFinite(length)) throw new Error('camera vector is degenerate');
  return [v[0]! / length, v[1]! / length, v[2]! / length];
}
function dot3(a: readonly number[], b: readonly number[]): number {
  return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}
function cross3(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
}
function viewProjection(eye: readonly number[], target: readonly number[]): Float32Array {
  const z = normalize3([eye[0]! - target[0]!, eye[1]! - target[1]!, eye[2]! - target[2]!]);
  const x = normalize3(cross3([0, 1, 0], z));
  const y = cross3(z, x);
  const view = new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot3(x, eye), -dot3(y, eye), -dot3(z, eye), 1,
  ]);
  const f = 1 / Math.tan(Math.PI / 8);
  const near = 0.1, far = 100;
  const projection = new Float32Array([
    f / (WIDTH / HEIGHT), 0, 0, 0,
    0, f, 0, 0,
    0, 0, far / (near - far), -1,
    0, 0, near * far / (near - far), 0,
  ]);
  const out = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      out[column * 4 + row] =
        projection[row]! * view[column * 4]! +
        projection[4 + row]! * view[column * 4 + 1]! +
        projection[8 + row]! * view[column * 4 + 2]! +
        projection[12 + row]! * view[column * 4 + 3]!;
    }
  }
  return out;
}
function sceneCamera(scene: ReturnType<typeof prepareViewerPatchGiScene>) {
  const points = scene.blockerTriangles.flatMap(triangle => [triangle.a, triangle.b, triangle.c]);
  const minimum = [Infinity, Infinity, Infinity], maximum = [-Infinity, -Infinity, -Infinity];
  for (const point of points) for (let axis = 0; axis < 3; axis += 1) {
    minimum[axis] = Math.min(minimum[axis]!, point[axis]!);
    maximum[axis] = Math.max(maximum[axis]!, point[axis]!);
  }
  const target = minimum.map((value, axis) => (value + maximum[axis]!) * 0.5);
  const span = Math.max(...minimum.map((value, axis) => maximum[axis]! - value), 1);
  const eye = [target[0]!, target[1]! + span * 0.65, target[2]! + span * 2.5];
  return { eye, target, matrix: viewProjection(eye, target) };
}
function materialData(draw: TerraPatchGiPbrRasterDraw): Float32Array {
  const material = draw.material ?? {
    baseColorFactor: new Float32Array([1, 1, 1, 1]),
    metallicFactor: 1,
    roughnessFactor: 1,
    emissiveFactor: new Float32Array([0, 0, 0]),
    alphaMode: 'OPAQUE' as const,
    alphaCutoff: 0.5,
    doubleSided: false,
  };
  const data = new Float32Array(MATERIAL_BYTES / 4);
  data.set(material.baseColorFactor, 0);
  data.set(material.emissiveFactor, 4);
  data[7] = material.emissiveStrength ?? 1;
  data[8] = material.metallicFactor;
  data[9] = material.roughnessFactor;
  data[10] = material.doubleSided ? 1 : 0;
  data[11] = 1;
  data[12] = 0; // OPAQUE.
  data[13] = material.alphaCutoff;
  data[14] = 1;
  for (const index of [16, 21, 24, 29, 32, 37]) data[index] = 1;
  return data;
}
function modelData(matrix: Float32Array): Float32Array {
  const data = new Float32Array(MODEL_BYTES / 4);
  data.set(matrix, 0);
  data.set(inverseTranspose3x3(matrix), 16);
  data[32] = determinant3x3(matrix) < 0 ? -1 : 1;
  data[35] = 1;
  return data;
}
function createBuffer(
  device: GPUDevice,
  label: string,
  data: ArrayBufferView,
  usage: GPUBufferUsageFlags,
): GPUBuffer {
  const buffer = device.createBuffer({ label, size: Math.max(4, data.byteLength), usage });
  const bytes = new Uint8Array(new ArrayBuffer(data.byteLength));
  bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  device.queue.writeBuffer(buffer, 0, bytes);
  return buffer;
}

async function renderImage(
  device: GPUDevice,
  pipeline: GPURenderPipeline,
  sceneGroup: GPUBindGroup,
  materialGroups: ReadonlyMap<TerraPatchGiPbrRasterDraw, GPUBindGroup>,
  modelGroups: ReadonlyMap<TerraPatchGiPbrRasterDraw, GPUBindGroup>,
  draws: readonly TerraPatchGiPbrRasterDraw[],
  drawBuffers: ReadonlyMap<TerraPatchGiPbrRasterDraw, { vertex: GPUBuffer; patch: GPUBuffer; index: GPUBuffer }>,
  giBuffer: GPUBuffer,
  lightBuffer: GPUBuffer,
  patchCount: number,
): Promise<Uint8Array> {
  const color = device.createTexture({
    label: 'patch GI PBR raster fixture color',
    size: [WIDTH, HEIGHT],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const depth = device.createTexture({
    label: 'patch GI PBR raster fixture depth',
    size: [WIDTH, HEIGHT],
    format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const giGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(3),
    entries: [
      { binding: 0, resource: { buffer: giBuffer, size: patchCount * 16 } },
      { binding: 1, resource: { buffer: lightBuffer, size: lightBuffer.size } },
    ],
  });
  const rowBytes = WIDTH * 4;
  const paddedRowBytes = Math.ceil(rowBytes / 256) * 256;
  const readback = device.createBuffer({
    label: 'patch GI PBR raster fixture image readback',
    size: paddedRowBytes * HEIGHT,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'patch GI PBR raster fixture' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: color.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, sceneGroup);
    pass.setBindGroup(3, giGroup);
    for (const draw of draws) {
      pass.setBindGroup(1, materialGroups.get(draw)!);
      pass.setBindGroup(2, modelGroups.get(draw)!);
      const drawBuffer = drawBuffers.get(draw);
      if (!drawBuffer) throw new Error('fixture draw buffers are missing');
      pass.setVertexBuffer(0, drawBuffer.vertex);
      pass.setVertexBuffer(1, drawBuffer.patch);
      pass.setIndexBuffer(drawBuffer.index, 'uint32');
      pass.drawIndexed(draw.indices.length);
    }
    pass.end();
    encoder.copyTextureToBuffer(
      { texture: color },
      { buffer: readback, bytesPerRow: paddedRowBytes, rowsPerImage: HEIGHT },
      [WIDTH, HEIGHT, 1],
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(readback.getMappedRange());
    const packed = new Uint8Array(WIDTH * HEIGHT * 4);
    for (let row = 0; row < HEIGHT; row += 1) {
      packed.set(mapped.subarray(row * paddedRowBytes, row * paddedRowBytes + rowBytes), row * rowBytes);
    }
    readback.unmap();
    return packed;
  } finally {
    readback.destroy();
    color.destroy();
    depth.destroy();
    giGroup; // bind groups are device-owned handles without explicit destruction.
  }
}

async function snapshotSurfaceBuffer(
  device: GPUDevice,
  source: GPUBuffer,
  patchCount: number,
  label: string,
  owned: GPUBuffer[],
): Promise<GPUBuffer> {
  const snapshot = device.createBuffer({
    label,
    size: patchCount * 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  owned.push(snapshot);
  const encoder = device.createCommandEncoder({ label: label + ' copy' });
  encoder.copyBufferToBuffer(source, 0, snapshot, 0, patchCount * 16);
  device.queue.submit([encoder.finish()]);
  return snapshot;
}

function countChangedPixels(a: Uint8Array, b: Uint8Array): { pixels: number; maxDelta: number } {
  let pixels = 0, maxDelta = 0;
  for (let offset = 0; offset < a.length; offset += 4) {
    let delta = 0;
    for (let channel = 0; channel < 3; channel += 1) {
      delta = Math.max(delta, Math.abs(a[offset + channel]! - b[offset + channel]!));
    }
    if (delta > 0) pixels += 1;
    maxDelta = Math.max(maxDelta, delta);
  }
  return { pixels, maxDelta };
}

export async function runTerraPatchGiPbrRasterFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const uncaptured: string[] = [];
  const onError = (event: Event) => uncaptured.push((event as GPUUncapturedErrorEvent).error.message);
  device.addEventListener('uncapturederror', onError);
  const owned: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let coordinator: Awaited<ReturnType<typeof createTerraPatchGiGlbGpuFrameCoordinator>> | undefined;
  const cpu = createTerraPatchGiGlbSceneControllerFixture();
  try {
    const scene = parseStaticSceneGLB(
      createViewerPatchGiEmissiveSampleGlb(),
      undefined,
      { emissiveStrengthHandling: 'external' },
    );
    const directLights = [
      { kind: 'point' as const, light: { position: [0, 5, 0] as const, intensity: [2, 1.5, 1] as const } },
      { kind: 'directional' as const, light: { directionToLight: [0, 1, 0] as const, irradiance: [0.4, 0.5, 0.6] as const } },
    ];
    const prepared = prepareViewerPatchGiScene(scene, { directLights });
    const samples = prepared.patches.map(patch => ({
      position: [
        Math.fround(patch.center[0] + patch.normal[0] * 0.05),
        Math.fround(patch.center[1] + patch.normal[1] * 0.05),
        Math.fround(patch.center[2] + patch.normal[2] * 0.05),
      ] as const,
      normal: patch.normal,
    }));
    let raster: TerraPatchGiPbrBridgeFrame['rasterScene'];
    coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(device, {
      patchCapacity: 128,
      blockerCapacity: 256,
      surfaceSampleCapacity: 128,
      spatialFilter: { radius: 5, minNormalDot: -0.25 },
      surfaceInterpolation: { radius: 5, minNormalDot: -0.25 },
    });
    const cpuController = cpu.controller;
    const firstCpu = cpuController.evaluate(scene, samples, { directLights });
    const firstBridge = await submitTerraPatchGiPbrBridgeFrame(coordinator, scene, samples, { directLights });
    raster = firstBridge.rasterScene;
    const firstGiSnapshot = await snapshotSurfaceBuffer(
      device, firstBridge.giFrame.surfaceRadianceBuffer, raster.patchCount, 'first-frame GI snapshot', owned,
    );
    const firstLightBuffer = createBuffer(
      device, 'exact PBR direct-light snapshot', firstBridge.directLights.data, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    owned.push(firstLightBuffer);
    const movedLights = [
      { kind: 'point' as const, light: { position: [2, 5, 1] as const, intensity: [2, 1.5, 1] as const } },
      { kind: 'directional' as const, light: { directionToLight: [0.2, 1, -0.1] as const, irradiance: [0.4, 0.5, 0.6] as const } },
    ];
    const movedCpu = cpuController.evaluate(scene, samples, { directLights: movedLights });
    const movedBridge = await submitTerraPatchGiPbrBridgeFrame(coordinator, scene, samples, { directLights: movedLights });
    const movedGiSnapshot = await snapshotSurfaceBuffer(
      device, movedBridge.giFrame.surfaceRadianceBuffer, raster.patchCount, 'moved-light GI snapshot', owned,
    );
    const movedLightBuffer = createBuffer(
      device, 'moved exact PBR direct-light snapshot', movedBridge.directLights.data, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    owned.push(movedLightBuffer);
    const darkScene: StaticSceneGLB = {
      ...scene,
      materials: scene.materials.map(material => ({
        ...material,
        emissiveFactor: new Float32Array([0, 0, 0]),
        emissiveStrength: 1,
      })),
    };
    const darkCpu = cpuController.evaluate(darkScene, samples);
    const darkBridge = await submitTerraPatchGiPbrBridgeFrame(coordinator, darkScene, samples);
    const darkGiSnapshot = await snapshotSurfaceBuffer(
      device, darkBridge.giFrame.surfaceRadianceBuffer, raster.patchCount, 'no-source GI snapshot', owned,
    );
    const noLights = createBuffer(
      device, 'empty exact PBR direct-light snapshot', darkBridge.directLights.data, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    owned.push(noLights);

    if (!firstCpu.surfaceIndirectRadiance.some(value => value > 0) ||
        !movedCpu.surfaceIndirectRadiance.some(value => value > 0)) {
      throw new Error('generated GLB fixture must produce a nonzero bounced diffuse contribution');
    }
    validateTerraPatchGiPbrBridgeLimits(device.limits, raster.patchCount, firstBridge.directLights.count);
    const pbrShader = device.createShaderModule({
      label: 'Terra production PBR + patch GI WGSL',
      code: createTerraPatchGiPbrMultiLightSdrShader(),
    });
    const compilation = await pbrShader.getCompilationInfo();
    const shaderErrors = compilation.messages.filter(message => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new Error('PBR GI WGSL compilation failed: ' + shaderErrors.map(message => message.message).join('\\n'));
    }
    const pipeline = device.createRenderPipeline({
      label: 'production Terra PBR shader plus one-bounce GI',
      layout: 'auto',
      vertex: {
        module: pbrShader,
        entryPoint: 'vertexMain',
        buffers: [
          {
            arrayStride: 64,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
              { shaderLocation: 2, offset: 24, format: 'float32x2' },
              { shaderLocation: 3, offset: 32, format: 'float32x4' },
              { shaderLocation: 4, offset: 48, format: 'float32x4' },
            ],
          },
          { arrayStride: 4, attributes: [{ shaderLocation: 5, offset: 0, format: 'uint32' }] },
        ],
      },
      fragment: {
        module: pbrShader,
        entryPoint: 'fragmentMain',
        targets: [{ format: 'rgba8unorm' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const pipelineInfo = await pipeline.getBindGroupLayout(0);
    if (!pipelineInfo) throw new Error('PBR shader failed to produce explicit bind-group layouts');

    const camera = sceneCamera(prepared);
    const sceneData = new Float32Array(SCENE_BYTES / 4);
    sceneData.set(camera.matrix, 0);
    sceneData.set([camera.eye[0]!, camera.eye[1]!, camera.eye[2]!, 1], 16);
    sceneData.set([2, 4, 3, 1000], 20);
    sceneData.set([4, 4, 4, 1], 24);
    const sceneBuffer = createBuffer(device, 'GI PBR scene uniforms', sceneData, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    owned.push(sceneBuffer);
    const shData = new Float32Array(SH_BYTES / 4);
    const shBuffer = createBuffer(device, 'GI PBR disabled diffuse SH', shData, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    owned.push(shBuffer);
    const sceneGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer, size: SCENE_BYTES } },
        { binding: 1, resource: { buffer: shBuffer, size: SH_BYTES } },
      ],
    });

    const fallbackSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const fallbackValues = [
      [255, 255, 255, 255],
      [0, 255, 0, 255],
      [255, 255, 255, 255],
      [128, 128, 255, 255],
    ];
    const fallbackTextures: GPUTexture[] = [];
    for (const [index, rgba] of fallbackValues.entries()) {
      const texture = device.createTexture({
        label: 'GI PBR fallback ' + index,
        size: [1, 1, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      textures.push(texture);
      fallbackTextures.push(texture);
      device.queue.writeTexture(
        { texture },
        new Uint8Array(rgba),
        { bytesPerRow: 4, rowsPerImage: 1 },
        [1, 1, 1],
      );
    }
    const views = fallbackTextures.map(texture => texture.createView());
    const materialDataByIndex = new Map<number | null, GPUBuffer>();
    const materialGroups = new Map<TerraPatchGiPbrRasterDraw, GPUBindGroup>();
    const modelGroups = new Map<TerraPatchGiPbrRasterDraw, GPUBindGroup>();
    const drawBuffers = new Map<TerraPatchGiPbrRasterDraw, { vertex: GPUBuffer; patch: GPUBuffer; index: GPUBuffer }>();
    for (const draw of raster.draws) {
      const key = draw.material ? scene.materials.indexOf(draw.material) : null;
      let materialBuffer = materialDataByIndex.get(key);
      if (!materialBuffer) {
        const data = materialData(draw);
        materialBuffer = createBuffer(device, 'GI PBR material factors', data, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        owned.push(materialBuffer);
        materialDataByIndex.set(key, materialBuffer);
      }
      materialGroups.set(draw, device.createBindGroup({
        layout: pipeline.getBindGroupLayout(1),
        entries: [
          { binding: 0, resource: { buffer: materialBuffer, size: MATERIAL_BYTES } },
          { binding: 1, resource: views[0]! }, { binding: 2, resource: fallbackSampler },
          { binding: 3, resource: views[1]! }, { binding: 4, resource: fallbackSampler },
          { binding: 5, resource: views[2]! }, { binding: 6, resource: fallbackSampler },
          { binding: 7, resource: views[3]! }, { binding: 8, resource: fallbackSampler },
          { binding: 9, resource: views[0]! }, { binding: 10, resource: fallbackSampler },
        ],
      }));
      const model = modelData(draw.worldMatrix);
      const modelBuffer = createBuffer(device, 'GI PBR mesh-instance model', model, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      owned.push(modelBuffer);
      modelGroups.set(draw, device.createBindGroup({
        layout: pipeline.getBindGroupLayout(2),
        entries: [{ binding: 0, resource: { buffer: modelBuffer, size: MODEL_BYTES } }],
      }));
      const vertex = createBuffer(device, 'GI PBR expanded vertices', draw.vertices, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
      const patch = createBuffer(device, 'GI PBR triangle patch ids', draw.patchIndices, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
      const index = createBuffer(device, 'GI PBR triangle indices', draw.indices, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
      owned.push(vertex, patch, index);
      drawBuffers.set(draw, { vertex, patch, index });
    }

    const zeroGi = device.createBuffer({
      label: 'zero indirect GI input for PBR comparison',
      size: raster.patchCount * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    owned.push(zeroGi);
    device.queue.writeBuffer(zeroGi, 0, new Float32Array(raster.patchCount * 4));

    const baseline = await renderImage(
      device, pipeline, sceneGroup, materialGroups, modelGroups, raster.draws, drawBuffers,
      zeroGi, noLights, raster.patchCount,
    );
    const directOnly = await renderImage(
      device, pipeline, sceneGroup, materialGroups, modelGroups, raster.draws, drawBuffers,
      zeroGi, firstLightBuffer, raster.patchCount,
    );
    const lit = await renderImage(
      device, pipeline, sceneGroup, materialGroups, modelGroups, raster.draws, drawBuffers,
      firstGiSnapshot, firstLightBuffer, raster.patchCount,
    );
    const moved = await renderImage(
      device, pipeline, sceneGroup, materialGroups, modelGroups, raster.draws, drawBuffers,
      movedGiSnapshot, movedLightBuffer, raster.patchCount,
    );
    const darkAgainstSamePbr = await renderImage(
      device, pipeline, sceneGroup, materialGroups, modelGroups, raster.draws, drawBuffers,
      darkGiSnapshot, noLights, raster.patchCount,
    );
    const directChange = countChangedPixels(baseline, directOnly);
    const litChange = countChangedPixels(directOnly, lit);
    const movedChange = countChangedPixels(lit, moved);
    const darkChange = countChangedPixels(baseline, darkAgainstSamePbr);
    if (directChange.pixels === 0 || directChange.maxDelta === 0) {
      throw new Error('the packed point + directional source snapshot did not affect direct PBR pixels');
    }
    if (litChange.pixels === 0 || litChange.maxDelta === 0) {
      throw new Error('nonzero interpolated GI buffer did not change any PBR raster pixels');
    }
    if (movedChange.pixels === 0 || movedChange.maxDelta === 0) {
      throw new Error('moving the point source did not change PBR pixels through the indirect buffer');
    }
    if (darkChange.pixels !== 0 || darkChange.maxDelta !== 0 ||
        darkCpu.surfaceIndirectRadiance.some(value => value !== 0)) {
      throw new Error('source-free GI must leave the PBR image identical to its zero-GI baseline');
    }
    if (uncaptured.length) throw new Error('uncaptured WebGPU errors: ' + uncaptured.join('; '));
    return [
      'PASS: selected GLB uses the production Terra PBR shader with an extra flat triangle id and GPU surface GI buffer.',
      'The same ordered point/directional light snapshot feeds direct Cook-Torrance PBR and the one-bounce diffuse solver; the raster adds GI once after direct and does not multiply the indirect term by albedo again.',
      'Observed changed pixels: direct sources vs empty=' + directChange.pixels + ', GI added after direct=' + litChange.pixels + ' (max byte delta ' + litChange.maxDelta + '), moved light snapshot=' + movedChange.pixels + ', source-free scene=' + darkChange.pixels + '.',
      'Limits: eight sources; 128 static OPAQUE triangles, untextured and without COLOR_0/double-sided materials, 32 KiB expanded geometry. Each triangle uses one centroid-derived GI sample across its pixels.',
      'Standalone raster fixture only; no viewer integration, per-fragment GI reconstruction, recursive GI, denoising, or performance claim.',
    ].join('\n');
  } finally {
    cpu.controller.dispose();
    await coordinator?.dispose();
    device.removeEventListener('uncapturederror', onError);
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* device loss */ } }
    for (const texture of textures) { try { texture.destroy(); } catch { /* device loss */ } }
    try { device.destroy(); } catch { /* cleanup */ }
  }
}

function createTerraPatchGiGlbSceneControllerFixture() {
  const controller = createTerraPatchGiGlbSceneController({
    historyWeight: 0,
    spatialFilter: { radius: 5, minNormalDot: -0.25 },
    surfaceInterpolation: { radius: 5, minNormalDot: -0.25 },
  });
  return { controller };
}

import { createTerraPatchGiGlbSceneController } from '../src/terra/gi/patch/patch-gi-glb-controller.ts';

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
void runTerraPatchGiPbrRasterFixture().then(message => {
  status.textContent = message;
  status.dataset.state = 'pass';
}).catch((error: unknown) => {
  status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
  status.dataset.state = 'fail';
});