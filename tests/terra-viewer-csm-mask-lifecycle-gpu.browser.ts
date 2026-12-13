import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { prepareViewerCsmCasters, uploadViewerCsmCasters } from '../src/terra/viewer/lighting/viewer-csm-casters.ts';
import { prepareViewerCsmMaskCasters } from '../src/terra/viewer/lighting/viewer-csm-mask-casters.ts';
import {
  createCascadedDirectionalShadowMaps,
} from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import {
  ViewerCsmMaskSceneLifecycle,
  type ViewerCsmMaskSceneSource,
} from '../src/terra/viewer/lighting/viewer-csm-mask-scene-lifecycle.ts';
import { createViewerCascadedShadowController } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import type { PerspectiveShadowCamera } from '../src/terra/lighting/shadows/cascaded-shadow.ts';
import { fitCascadedShadowBlendMaps } from '../src/terra/lighting/shadows/cascaded-shadow-blend-fit.ts';

const output = document.querySelector<HTMLPreElement>('#result');
if (!output) throw new Error('Missing CSM MASK lifecycle fixture output.');

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function align4(value: number): number {
  return (value + 3) & ~3;
}

async function makeAlphaPng(alpha: number): Promise<Uint8Array> {
  const canvas = document.createElement('canvas');
  canvas.width = 1;
  canvas.height = 1;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('2D canvas is unavailable for the generated GLB image.');
  context.putImageData(new ImageData(new Uint8ClampedArray([255, 255, 255, alpha]), 1, 1), 0, 0);
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(value => value ? resolve(value) : reject(new Error('PNG encoding failed')), 'image/png');
  });
  return new Uint8Array(await blob.arrayBuffer());
}

/** Make a self-contained GLB with an OPAQUE upper half and a full-UV MASK plane. */
function buildMaskGlb(png: Uint8Array): Uint8Array {
  const chunks: Uint8Array[] = [];
  const views: Array<{ buffer: number; byteOffset: number; byteLength: number; target?: number }> = [];
  let total = 0;
  const append = (bytes: Uint8Array, target?: number): number => {
    const offset = align4(total);
    if (offset > total) chunks.push(new Uint8Array(offset - total));
    chunks.push(bytes);
    total = offset + bytes.byteLength;
    views.push({ buffer: 0, byteOffset: offset, byteLength: bytes.byteLength, ...(target === undefined ? {} : { target }) });
    return views.length - 1;
  };
  const floats = (values: number[]) => new Uint8Array(new Float32Array(values).buffer);
  const uint16 = (values: number[]) => new Uint8Array(new Uint16Array(values).buffer);

  const opaquePositionView = append(floats([
    -20, 1, -2, 20, 1, -2, -20, 4, -2,
    20, 1, -2, 20, 4, -2, -20, 4, -2,
  ]), 34962);
  const opaqueIndexView = append(uint16([0, 1, 2, 3, 4, 5]), 34963);
  const maskPositionView = append(floats([
    -20, -20, -3, 20, -20, -3, -20, 20, -3, 20, 20, -3,
  ]), 34962);
  const uvView = append(floats([0, 0, 1, 0, 0, 1, 1, 1]), 34962);
  const maskIndexView = append(uint16([0, 1, 2, 2, 1, 3]), 34963);
  const imageView = append(png);

  const binaryLength = align4(total);
  if (binaryLength > total) chunks.push(new Uint8Array(binaryLength - total));
  const binary = new Uint8Array(binaryLength);
  let binaryOffset = 0;
  for (const chunk of chunks) {
    binary.set(chunk, binaryOffset);
    binaryOffset += chunk.byteLength;
  }
  const accessors = [
    { bufferView: opaquePositionView, componentType: 5126, count: 6, type: 'VEC3', min: [-20, 1, -2], max: [20, 4, -2] },
    { bufferView: opaqueIndexView, componentType: 5123, count: 6, type: 'SCALAR' },
    { bufferView: maskPositionView, componentType: 5126, count: 4, type: 'VEC3', min: [-20, -20, -3], max: [20, 20, -3] },
    { bufferView: uvView, componentType: 5126, count: 4, type: 'VEC2' },
    { bufferView: maskIndexView, componentType: 5123, count: 6, type: 'SCALAR' },
  ];
  const json = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews: views,
    accessors,
    images: [{ bufferView: imageView, mimeType: 'image/png' }],
    samplers: [{ magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 }],
    textures: [{ source: 0, sampler: 0 }],
    materials: [
      { name: 'Opaque baseline', alphaMode: 'OPAQUE', pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1] } },
      {
        name: 'Alpha tested mask',
        alphaMode: 'MASK',
        alphaCutoff: 0.5,
        pbrMetallicRoughness: {
          baseColorFactor: [1, 1, 1, 1],
          baseColorTexture: { index: 0, texCoord: 0 },
        },
      },
    ],
    meshes: [{
      primitives: [
        { attributes: { POSITION: 0 }, indices: 1, material: 0, mode: 4 },
        { attributes: { POSITION: 2, TEXCOORD_0: 3 }, indices: 4, material: 1, mode: 4 },
      ],
    }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = align4(jsonBytes.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binary.byteLength;
  const glb = new ArrayBuffer(totalLength);
  const view = new DataView(glb);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  new Uint8Array(glb, 20, jsonBytes.byteLength).set(jsonBytes);
  new Uint8Array(glb, 20 + jsonBytes.byteLength, jsonLength - jsonBytes.byteLength).fill(0x20);
  const binaryHeader = 20 + jsonLength;
  view.setUint32(binaryHeader, binary.byteLength, true);
  view.setUint32(binaryHeader + 4, 0x004e4942, true);
  new Uint8Array(glb, binaryHeader + 8).set(binary);
  return new Uint8Array(glb);
}

function addressMode(value: number): GPUAddressMode {
  if (value === 33071) return 'clamp-to-edge';
  if (value === 33648) return 'mirror-repeat';
  return 'repeat';
}

function receiverProbeWorldXY(
  lightViewProjection: Float32Array,
  pixelX: number,
  pixelY: number,
  width: number,
  height: number,
): readonly [number, number] {
  const ndcX = 2 * (pixelX + 0.5) / width - 1;
  const ndcY = 1 - 2 * (pixelY + 0.5) / height;
  return [
    (ndcX - lightViewProjection[12]!) / lightViewProjection[0]!,
    (ndcY - lightViewProjection[13]!) / lightViewProjection[5]!,
  ];
}

async function loadSceneSource(device: GPUDevice, glbBytes: Uint8Array): Promise<{
  source: ViewerCsmMaskSceneSource;
  opaquePositions: Float32Array;
  maskDiagnostics: ReturnType<typeof prepareViewerCsmMaskCasters>;
}> {
  const parsed = parseGLB(glbBytes);
  const staticMesh = parseStaticGLB(glbBytes, {
    sceneHandling: 'external',
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const scene = {
    scene: importGltfScene(parsed.json),
    primitives: staticMesh.primitives,
    materials: staticMesh.materials,
  };
  const opaque = prepareViewerCsmCasters(scene);
  const maskDiagnostics = prepareViewerCsmMaskCasters(scene, parsed.json);
  const images = await resolveGltfTextureImages(parsed.json, parsed.bin ? [parsed.bin] : []);
  const imageTextures = new Map<number, GPUTexture>();
  const samplers = new Map<number | null, GPUSampler>();
  const bindings = new Map<number, { view: GPUTextureView; sampler: GPUSampler }>();
  let fallback: GPUTexture | undefined;
  let disposed = false;

  const source: ViewerCsmMaskSceneSource = {
    scene,
    document: parsed.json,
    resolveTexture(textureIndex) {
      if (disposed) throw new Error('scene texture cache is disposed');
      if (textureIndex === null) {
        if (!fallback) {
          fallback = device.createTexture({
            label: 'MASK lifecycle white fallback',
            size: [1, 1, 1],
            format: 'rgba8unorm',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
          });
          device.queue.writeTexture({ texture: fallback }, new Uint8Array([255, 255, 255, 255]),
            { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
        }
        let sampler = samplers.get(null);
        if (!sampler) {
          sampler = device.createSampler({ minFilter: 'nearest', magFilter: 'nearest', mipmapFilter: 'nearest' });
          samplers.set(null, sampler);
        }
        return { view: fallback.createView(), sampler };
      }
      const cached = bindings.get(textureIndex);
      if (cached) return cached;
      const image = images.textures[textureIndex];
      if (!image || image.textureIndex !== textureIndex) throw new Error('glTF texture index is unresolved: ' + textureIndex);
      let texture = imageTextures.get(image.imageIndex);
      if (!texture) {
        texture = device.createTexture({
          label: 'MASK lifecycle GLB image ' + image.imageIndex,
          size: [image.image.width, image.image.height, 1],
          format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        device.queue.copyExternalImageToTexture(
          { source: image.image },
          { texture },
          [image.image.width, image.image.height, 1],
        );
        imageTextures.set(image.imageIndex, texture);
      }
      let sampler = samplers.get(image.samplerIndex);
      if (!sampler) {
        const effective = image.sampler.effective;
        sampler = device.createSampler({
          addressModeU: addressMode(effective.wrapS),
          addressModeV: addressMode(effective.wrapT),
          magFilter: effective.magFilter === 'auto' || effective.magFilter === 9729 ? 'linear' : 'nearest',
          minFilter: effective.minFilter === 'auto' || effective.minFilter === 9729 ||
            effective.minFilter === 9985 || effective.minFilter === 9987 ? 'linear' : 'nearest',
          mipmapFilter: effective.minFilter === 9984 || effective.minFilter === 9985 ? 'nearest' : 'linear',
        });
        samplers.set(image.samplerIndex, sampler);
      }
      const binding = { view: texture.createView(), sampler };
      bindings.set(textureIndex, binding);
      return binding;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const texture of imageTextures.values()) texture.destroy();
      fallback?.destroy();
      images.dispose();
    },
  };
  return { source, opaquePositions: opaque.positions, maskDiagnostics };
}

interface ReceiverResources {
  readonly pipeline: GPURenderPipeline;
  readonly pixels: GPUBuffer;
  readonly target: GPUTexture;
  readonly readback: GPUBuffer;
  readonly groupLayout: GPUBindGroupLayout;
}

async function createReceiver(
  device: GPUDevice,
  receiverLayout: GPUBindGroupLayout,
): Promise<ReceiverResources> {
  const module = device.createShaderModule({ code: `
struct Probes { pixel: array<vec4<i32>, 3> };
struct Out { @builtin(position) position: vec4<f32> };
@group(0) @binding(0) var nearDepth: texture_depth_2d;
@group(0) @binding(1) var farDepth: texture_depth_2d;
@group(0) @binding(2) var compareSampler: sampler_comparison;
@group(1) @binding(0) var<uniform> probes: Probes;
@vertex fn vs(@builtin(vertex_index) index: u32) -> Out {
  var points = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var out: Out;
  out.position = vec4<f32>(points[index], 0.0, 1.0);
  return out;
}
@fragment fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let index = min(u32(position.x), 2u);
  let depth = textureLoad(nearDepth, probes.pixel[index].xy, 0);
  return vec4<f32>(depth, depth, depth, 1.0);
}
` });
  const probeLayout = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 48 } }],
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [receiverLayout, probeLayout] });
  device.pushErrorScope('validation');
  const pipeline = device.createRenderPipeline({
    layout,
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const pipelineError = await device.popErrorScope();
  if (pipelineError) throw new Error('receiver pipeline validation failed: ' + pipelineError.message);
  const pixels = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(pixels, 0, new Int32Array([32, 16, 0, 0, 32, 48, 0, 0, 48, 48, 0, 0]));
  const target = device.createTexture({
    label: 'MASK lifecycle receiver pixels',
    size: [3, 1, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const readback = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  return { pipeline, pixels, target, readback, groupLayout: probeLayout };
}

async function readReceiver(buffer: GPUBuffer): Promise<number[]> {
  await buffer.mapAsync(GPUMapMode.READ);
  try {
    const bytes = new Uint8Array(buffer.getMappedRange());
    return [bytes[0]!, bytes[4]!, bytes[8]!];
  } finally {
    buffer.unmap();
  }
}

function encodeReceiver(
  receiver: ReceiverResources,
  encoder: GPUCommandEncoder,
  receiverBindGroup: GPUBindGroup,
  probeGroup: GPUBindGroup,
): void {
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: receiver.target.createView(),
      loadOp: 'clear',
      storeOp: 'store',
      clearValue: { r: 1, g: 1, b: 1, a: 1 },
    }],
  });
  pass.setPipeline(receiver.pipeline);
  pass.setBindGroup(0, receiverBindGroup);
  pass.setBindGroup(1, probeGroup);
  pass.draw(3);
  pass.end();
  encoder.copyTextureToBuffer(
    { texture: receiver.target },
    { buffer: receiver.readback, bytesPerRow: 256, rowsPerImage: 1 },
    [3, 1, 1],
  );
}

const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0],
  forward: [0, 0, -1],
  up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3,
  aspect: 1,
  nearDistance: 1,
  farDistance: 10,
};

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));

  let lifecycle: ViewerCsmMaskSceneLifecycle | undefined;
  let controller: Awaited<ReturnType<typeof createViewerCascadedShadowController>> | undefined;
  let baseline: GPUBuffer | undefined;
  let receiver: ReceiverResources | undefined;
  try {
    const opaqueGlb = buildMaskGlb(await makeAlphaPng(255));
    const transparentGlb = buildMaskGlb(await makeAlphaPng(0));
    const firstOpaque = await loadSceneSource(device, opaqueGlb);
    const baselinePrepared = prepareViewerCsmCasters(firstOpaque.source.scene);
    baseline = await uploadViewerCsmCasters(device, {
      positions: baselinePrepared.positions,
      vertexCount: baselinePrepared.vertexCount,
      casterCount: baselinePrepared.casterCount,
      omittedMaskCount: baselinePrepared.omittedMaskCount,
      omittedBlendCount: baselinePrepared.omittedBlendCount,
      byteLength: baselinePrepared.byteLength,
    }, 'MASK lifecycle OPAQUE baseline');
    firstOpaque.source.dispose();
    const baselineBatch = {
      positions: baseline,
      vertexCount: baselinePrepared.vertexCount,
      casterCount: baselinePrepared.casterCount,
    };

    const config = {
      width: 64,
      height: 64,
      cascadeCount: 2,
      logarithmicBlend: 0,
      lightDepthPadding: 2,
    } as const;
    const diagnosticFits = fitCascadedShadowBlendMaps(camera, [0, 0, -1], {
      nearDistance: camera.nearDistance,
      farDistance: camera.farDistance,
      cascadeCount: config.cascadeCount,
      logarithmicBlend: config.logarithmicBlend,
      width: config.width,
      height: config.height,
      lightDepthPadding: config.lightDepthPadding,
      overlapFraction: 0,
    });
    const maskProbeDiagnostics = {
      map0PixelToWorldXY: [[32, 16], [32, 48], [48, 48]].map(([x, y]) =>
        receiverProbeWorldXY(diagnosticFits.fits[0]!.lightViewProjection, x!, y!, config.width, config.height)),
      maskVertexCount: firstOpaque.maskDiagnostics.vertexCount,
      maskDraws: firstOpaque.maskDiagnostics.draws,
      firstMaskVertexFloats: Array.from(firstOpaque.maskDiagnostics.vertices.slice(0, 18)),
    };
    const maps = await createCascadedDirectionalShadowMaps(device, config);
    controller = await createViewerCascadedShadowController(device, config, {
      resourceFactory: async () => maps,
    });
    controller.setEnabled(true);
    receiver = await createReceiver(device, controller.receiverBindGroupLayout!);
    const probeGroup = device.createBindGroup({
      layout: receiver.groupLayout,
      entries: [{ binding: 0, resource: { buffer: receiver.pixels, size: 48 } }],
    });
    lifecycle = new ViewerCsmMaskSceneLifecycle({
      device,
      lightMatrixBindGroupLayout: maps.casterMatrixBindGroupLayout,
    });

    const load = (bytes: Uint8Array) => async (signal: AbortSignal): Promise<ViewerCsmMaskSceneSource> => {
      if (signal.aborted) throw new DOMException('scene load was aborted', 'AbortError');
      return (await loadSceneSource(device, bytes)).source;
    };
    const casterBatch = baselineBatch;
    let receiverPassCount = 0;
    let maskCallbackCount = 0;
    const renderReceiver = (encoder: GPUCommandEncoder, plan: Parameters<
      NonNullable<typeof controller>['submitFrame']
    >[3] extends (encoder: GPUCommandEncoder, plan: infer P) => void ? P : never) => {
      receiverPassCount += 1;
      encodeReceiver(receiver!, encoder, plan.receiverBindGroup, probeGroup);
    };
    const frame = async (callback?: NonNullable<typeof lifecycle>['encodeAdditionalCasters']): Promise<number[] | undefined> => {
      const selectedCallback = callback ?? lifecycle!.encodeAdditionalCasters;
      const diagnosticCallback = selectedCallback
        ? (pass: GPURenderPassEncoder, matrixGroup: GPUBindGroup, cascadeIndex: number) => {
            maskCallbackCount += 1;
            selectedCallback(pass, matrixGroup, cascadeIndex);
          }
        : undefined;
      const plan = controller!.submitFrame(
        camera,
        [0, 0, -1],
        casterBatch,
        renderReceiver,
        undefined,
        diagnosticCallback,
      );
      if (!plan) return undefined;
      return readReceiver(receiver!.readback);
    };
    const runtimeDiagnostics = () => ({
      maskCallbackCount,
      uncapturedGpuErrors: uncaptured.map(error => 'message' in error ? error.message : String(error)),
    });

    assert(await lifecycle.selectScene(load(opaqueGlb)), 'initial opaque-MASK GLB selection should commit');
    assert(lifecycle.canSubmitCsmFrame && lifecycle.hasMaskDraws, 'ready MASK scene must allow complete CSM frame submission');
    const opaqueMask = await frame();
    assert(opaqueMask, 'opaque MASK receiver frame was not submitted');
    assert(opaqueMask[0]! < 250,
      'baseline OPAQUE caster did not write to the receiver-visible CSM map: ' + JSON.stringify({
        receiverPixels: opaqueMask, geometryAndProjection: maskProbeDiagnostics, gpu: runtimeDiagnostics(),
      }));
    assert(opaqueMask[1]! < 250 && opaqueMask[2]! < 250,
      'opaque alpha-tested MASK texture did not write receiver-visible depth: ' + JSON.stringify({
        receiverPixels: opaqueMask, geometryAndProjection: maskProbeDiagnostics, gpu: runtimeDiagnostics(),
      }));
    assert(await lifecycle.selectScene(load(transparentGlb)), 'transparent MASK GLB selection should commit');
    const transparentMask = await frame();
    assert(transparentMask, 'transparent MASK receiver frame was not submitted');
    assert(transparentMask[0]! < 250, 'OPAQUE baseline was lost after the scene switch: ' + transparentMask);
    assert(transparentMask[1] === 255 && transparentMask[2] === 255,
      'transparent MASK unexpectedly wrote depth instead of leaving the receiver-visible map clear: ' + transparentMask);
    const staleTransparentCallback = lifecycle.encodeAdditionalCasters;
    assert(staleTransparentCallback, 'transparent-generation callback was not published');

    // A callback captured from the previous selected generation must abort the
    // whole CSM map command buffer and suppress its receiver pass.
    const callbacksBeforeStale = receiverPassCount;
    assert(await lifecycle.selectScene(load(opaqueGlb)), 'next opaque MASK generation should commit');
    const staleResult = await frame(staleTransparentCallback);
    assert(staleResult === undefined, 'stale MASK generation unexpectedly submitted a receiver frame');
    assert(receiverPassCount === callbacksBeforeStale,
      'stale MASK generation reached receiver encoding after invalidation');
    assert(lifecycle.canSubmitCsmFrame && lifecycle.encodeAdditionalCasters,
      'current MASK generation did not recover after stale callback rejection');

    const recoveredOpaqueMask = await frame();
    assert(recoveredOpaqueMask, 'current MASK generation failed to submit after stale callback was rejected');
    assert(recoveredOpaqueMask[0]! < 250 && recoveredOpaqueMask[1]! < 250 && recoveredOpaqueMask[2]! < 250,
      'current opaque MASK generation did not replace the transparent generation: ' + recoveredOpaqueMask);
    assert(controller!.error === undefined, 'controller retained a failed-frame error after a valid retry');
    assert(uncaptured.length === 0,
      'uncaptured WebGPU error: ' + (uncaptured[0] && 'message' in uncaptured[0] ? uncaptured[0].message : String(uncaptured[0])));

    output.textContent = JSON.stringify({
      status: 'PASS',
      source: 'Generated self-contained GLB parsed by production GLB/static-scene/image loaders',
      opaqueSceneReceiverReadback: opaqueMask,
      transparentSceneReceiverReadback: transparentMask,
      recoveredSceneReceiverReadback: recoveredOpaqueMask,
      staleGeneration: {
        receiverCallbackSuppressed: receiverPassCount === callbacksBeforeStale + 1,
        result: 'controller returned undefined; no stale receiver submit',
      },
      note: 'Exercises selected-scene MASK lifecycle, cached texture/sampler resolution, actual CSM depth maps, and receiver bind group; no viewer integration or quality/performance claim.',
    }, null, 2);
  } finally {
    await lifecycle?.dispose();
    controller?.dispose();
    baseline?.destroy();
    receiver?.pixels.destroy();
    receiver?.target.destroy();
    receiver?.readback.destroy();
    device.destroy();
  }
}

run().catch(error => {
  output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
