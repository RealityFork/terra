import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { createViewerHiZDepthPrepass, type ViewerHiZStaticDepthDraw } from '../src/terra/viewer/geometry/viewer-hiz-depth-prepass.ts';
import { createViewerHiZPyramid } from '../src/terra/viewer/geometry/viewer-hiz-pyramid.ts';
import { createViewerHiZStaticClusterOrchestrator } from '../src/terra/viewer/geometry/viewer-hiz-cluster-orchestrator.ts';
import { selectViewerHiZOccluderSubset, type ViewerHiZOccluderCandidate } from '../src/terra/viewer/geometry/viewer-hiz-occluder-selection.ts';
import { ViewerHiZOccluderSelectionCache } from '../src/terra/viewer/geometry/viewer-hiz-occluder-selection-cache.ts';

const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function makeMovingOccluderGlb(): Uint8Array {
  const positions = new Float32Array([
    -0.25, -0.25, 0,  0.25, -0.25, 0,
     0.25,  0.25, 0, -0.25,  0.25, 0,
  ]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  const binary = new Uint8Array(positions.byteLength + indices.byteLength);
  binary.set(new Uint8Array(positions.buffer), 0);
  binary.set(new Uint8Array(indices.buffer), positions.byteLength);
  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: positions.byteLength, target: 34962 },
      { buffer: 0, byteOffset: positions.byteLength, byteLength: indices.byteLength, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3', min: [-0.25, -0.25, 0], max: [0.25, 0.25, 0] },
      { bufferView: 1, componentType: 5123, count: 6, type: 'SCALAR', min: [0], max: [3] },
    ],
    meshes: [{ name: 'shared imported quad', primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
    nodes: [
      { name: 'large moving occluder', translation: [0, 0, 0.2], scale: [2, 2, 1], mesh: 0 },
      { name: 'red target behind occluder', translation: [0, 0, 0.7], scale: [0.6, 0.6, 1], mesh: 0 },
      { name: 'green visible target', translation: [0.72, 0, 0.7], scale: [0.6, 0.6, 1], mesh: 0 },
    ],
    scenes: [{ nodes: [0, 1, 2] }],
    scene: 0,
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const binLength = Math.ceil(binary.byteLength / 4) * 4;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

function writeBuffer(device: GPUDevice, buffer: GPUBuffer, source: ArrayBufferView): void {
  const copy = new Uint8Array(new ArrayBuffer(source.byteLength));
  copy.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  device.queue.writeBuffer(buffer, 0, copy.buffer as ArrayBuffer);
}

function countColors(bytes: Uint8Array): { red: number; green: number; blue: number } {
  let red = 0, green = 0, blue = 0;
  for (let i = 0; i < bytes.length; i += 4) {
    const r = bytes[i]!, g = bytes[i + 1]!, b = bytes[i + 2]!;
    if (r > 180 && g < 80 && b < 80) red++;
    if (g > 180 && r < 80 && b < 80) green++;
    if (b > 180 && r < 80 && g < 80) blue++;
  }
  return { red, green, blue };
}

interface RasterResult {
  readonly args: Uint32Array;
  readonly pixels: Uint8Array;
  readonly colors: { red: number; green: number; blue: number };
}

export async function runViewerHiZOccluderCacheBrowserFixture(
  device: GPUDevice,
  result: HTMLElement,
): Promise<void> {
  const width = 64, height = 64;
  const resources: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  const cache = new ViewerHiZOccluderSelectionCache();
  let pixelMapped = false;
  let argsMapped = false;
  let pixelReadback: GPUBuffer | undefined;
  let argsReadback: GPUBuffer | undefined;
  try {
    const imported = parseStaticSceneGLB(makeMovingOccluderGlb());
    const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 2 });
    const adapter = createViewerHiZGltfClusterAdapter(prepared);
    const initial = adapter.updateWorldBounds();
    if (initial.state !== 'ready' || initial.commands.length !== 3 || initial.failOpenCommandCount !== 0) {
      throw new Error('imported shared-mesh GLB did not produce three finite instance commands');
    }

    const primitive = prepared.primitives[0]!;
    const vertices = device.createBuffer({
      label: 'GLB shared quad positions',
      size: primitive.primitive.positions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const indices = device.createBuffer({
      label: 'GLB shared quad cluster indices',
      size: primitive.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    resources.push(vertices, indices);
    writeBuffer(device, vertices, primitive.primitive.positions);
    writeBuffer(device, indices, primitive.indices);

    const drawRecords: Array<{ draw: ViewerHiZStaticDepthDraw; model: Float32Array; params: GPUBuffer; group: GPUBindGroup }> = [];
    const drawModule = device.createShaderModule({
      label: 'selection-cache fixture color shader',
      code: `struct Params { model: mat4x4f, color: vec4f };
@group(0) @binding(0) var<uniform> params: Params;
struct Out { @builtin(position) position: vec4f, @location(0) color: vec4f };
@vertex fn vs(@location(0) p: vec3f) -> Out {
 var o: Out; o.position = params.model * vec4f(p, 1.0); o.color = params.color; return o;
}
@fragment fn fs(i: Out) -> @location(0) vec4f { return i.color; }`,
    });
    const colorPipeline = device.createRenderPipeline({
      label: 'GLB cache fixture indexed indirect raster',
      layout: 'auto',
      vertex: {
        module: drawModule,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
      },
      fragment: { module: drawModule, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });
    const layout = colorPipeline.getBindGroupLayout(0);
    const colors = new Map([[0, [0, 0, 1, 1]], [1, [1, 0, 0, 1]], [2, [0, 1, 0, 1]]] as const);
    for (const command of initial.commands) {
      const model = new Float32Array(imported.scene.getNode(command.nodeIndex)!.getWorldMatrix());
      const values = new Float32Array(20);
      values.set(model);
      values.set(colors.get(command.nodeIndex)!, 16);
      const params = device.createBuffer({
        label: 'GLB draw color/model ' + command.nodeIndex,
        size: values.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      resources.push(params);
      writeBuffer(device, params, values);
      const group = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: params } }] });
      drawRecords[command.commandIndex] = {
        model,
        params,
        group,
        draw: {
          visible: true,
          alphaMode: 'OPAQUE',
          doubleSided: true,
          vertexBuffer: vertices,
          indexBuffer: indices,
          indexFormat: 'uint32',
          indexCount: command.indexCount,
          firstIndex: command.firstIndex,
          baseVertex: command.baseVertex,
          modelMatrix: model,
        },
      };
    }

    pixelReadback = device.createBuffer({
      label: 'GLB cache fixture pixels',
      size: width * height * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    argsReadback = device.createBuffer({
      label: 'GLB cache fixture indirect args',
      size: initial.commands.length * 20,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    resources.push(pixelReadback, argsReadback);

    const options = {
      viewportWidth: width,
      viewportHeight: height,
      minProjectedAreaPixels: 0,
      maxSelectedDraws: 1,
      maxSelectedTriangles: 100,
    };
    const sceneIdentity = {};
    const deviceIdentity = device as unknown as object;

    const currentCandidates = () => {
      const update = adapter.updateWorldBounds();
      if (update.state !== 'ready') throw new Error('GLB adapter entered fallback');
      const candidates: ViewerHiZOccluderCandidate[] = update.commands.map((command) => {
        const record = drawRecords[command.commandIndex]!;
        record.model.set(imported.scene.getNode(command.nodeIndex)!.getWorldMatrix());
        const values = new Float32Array(20);
        values.set(record.model);
        values.set(colors.get(command.nodeIndex)!, 16);
        writeBuffer(device, record.params, values);
        return { draw: record.draw, worldBounds: command.bounds };
      });
      return { update, candidates };
    };

    const runRaster = async (selected: readonly ViewerHiZStaticDepthDraw[], clusters: typeof initial.commands): Promise<RasterResult> => {
      const prepass = await createViewerHiZDepthPrepass(device, {
        width, height, maxDrawCount: 3, maxFramesInFlight: 1, vertexStrideBytes: 12,
      });
      textures.push(prepass.depthTexture);
      const pyramid = await createViewerHiZPyramid(device, width, height, prepass.depthView);
      const orchestrator = await createViewerHiZStaticClusterOrchestrator(
        device,
        pyramid,
        clusters.map((command) => ({ bounds: command.bounds, draw: command.draw })),
        IDENTITY,
        { maxFramesInFlight: 1, depthBias: 0 },
      );
      const color = device.createTexture({
        label: 'GLB cache comparison raster target',
        size: { width, height },
        format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      textures.push(color);
      const encoder = device.createCommandEncoder({ label: 'current-transform depth → Hi-Z → indirect raster' });
      const depthFrame = prepass.encode(encoder, IDENTITY, selected);
      const hizFrame = orchestrator.encode(encoder, IDENTITY);
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: color.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
        depthStencilAttachment: {
          view: prepass.depthView,
          depthLoadOp: 'load',
          depthStoreOp: 'store',
        },
      });
      pass.setPipeline(colorPipeline);
      pass.setVertexBuffer(0, vertices);
      pass.setIndexBuffer(indices, 'uint32');
      for (const command of clusters) {
        pass.setBindGroup(0, drawRecords[command.commandIndex]!.group);
        pass.drawIndexedIndirect(hizFrame.commandsBuffer, command.commandIndex * 20);
      }
      pass.end();
      encoder.copyBufferToBuffer(hizFrame.commandsBuffer, 0, argsReadback!, 0, clusters.length * 20);
      encoder.copyTextureToBuffer(
        { texture: color },
        { buffer: pixelReadback!, bytesPerRow: width * 4, rowsPerImage: height },
        { width, height },
      );
      const submitted = hizFrame.submit();
      await Promise.all([
        submitted,
        depthFrame.releaseAfter(device.queue.onSubmittedWorkDone()),
        pixelReadback!.mapAsync(GPUMapMode.READ).then(() => { pixelMapped = true; }),
        argsReadback!.mapAsync(GPUMapMode.READ).then(() => { argsMapped = true; }),
      ]);
      const pixels = new Uint8Array(pixelReadback!.getMappedRange().slice(0));
      const args = new Uint32Array(argsReadback!.getMappedRange().slice(0));
      pixelReadback!.unmap(); pixelMapped = false;
      argsReadback!.unmap(); argsMapped = false;
      orchestrator.dispose();
      pyramid.dispose();
      prepass.dispose();
      color.destroy();
      textures.splice(textures.indexOf(prepass.depthTexture), 1);
      return { args, pixels, colors: countColors(pixels) };
    };

    const collectSelection = (frameNumber: number) => {
      const { update, candidates } = currentCandidates();
      const direct = selectViewerHiZOccluderSubset(candidates, IDENTITY, options);
      const cached = cache.select({
        sceneIdentity, deviceIdentity, geometryGeneration: 0, frameNumber,
        refreshIntervalFrames: 4, candidates, clipFromWorld: IDENTITY, options,
      });
      return { update, candidates, direct, cached };
    };

    imported.scene.getNode(0)!.updateWorldMatrix(true);
    const frame0 = collectSelection(0);
    if (frame0.cached.refreshed !== true || frame0.cached.selection.draws.length !== 1) {
      throw new Error('initial selection cache did not produce one current occluder');
    }
    const firstDirect = await runRaster(frame0.direct.draws, frame0.update.commands);
    const firstCached = await runRaster(frame0.cached.selection.draws, frame0.update.commands);
    if (firstDirect.args.some((value, index) => value !== firstCached.args[index]) ||
        firstDirect.pixels.some((value, index) => value !== firstCached.pixels[index])) {
      throw new Error('frame 0 cached raster differs from direct selection');
    }
    if (firstCached.colors.red !== 0 || firstCached.colors.green === 0) {
      throw new Error('frame 0 expected center red target occluded and right green target visible: ' +
        JSON.stringify(firstCached.colors));
    }

    const moved = imported.scene.getNode(0)!.localMatrix;
    moved[12] = -1.4;
    imported.scene.getNode(0)!.setLocalMatrix(moved).updateWorldMatrix(true);
    const frame1 = collectSelection(1);
    if (frame1.cached.refreshed !== false || frame1.cached.ageFrames !== 1) {
      throw new Error('frame 1 did not exercise a cache hit');
    }
    if (frame1.cached.selection.draws[0] !== drawRecords[0]!.draw ||
        Math.abs(drawRecords[0]!.model[12]! + 1.4) > 1e-6) {
      throw new Error('cache hit did not return the current draw with its moved model matrix');
    }
    const secondDirect = await runRaster(frame1.direct.draws, frame1.update.commands);
    const secondCached = await runRaster(frame1.cached.selection.draws, frame1.update.commands);
    if (secondDirect.args.some((value, index) => value !== secondCached.args[index]) ||
        secondDirect.pixels.some((value, index) => value !== secondCached.pixels[index])) {
      throw new Error('frame 1 cached raster differs from direct selection after occluder movement');
    }
    if (secondCached.colors.red === 0 || secondCached.colors.green === 0) {
      throw new Error('fresh depth with moved cached draw should reveal both targets: ' +
        JSON.stringify(secondCached.colors));
    }

    const replacementScene = {};
    const replacementDevice = {};
    const sceneChanged = cache.select({
      sceneIdentity: replacementScene, deviceIdentity, geometryGeneration: 0, frameNumber: 2,
      refreshIntervalFrames: 4, candidates: frame1.candidates, clipFromWorld: IDENTITY, options,
    });
    const deviceChanged = cache.select({
      sceneIdentity: replacementScene, deviceIdentity: replacementDevice, geometryGeneration: 0, frameNumber: 3,
      refreshIntervalFrames: 4, candidates: frame1.candidates, clipFromWorld: IDENTITY, options,
    });
    const generationChanged = cache.select({
      sceneIdentity: replacementScene, deviceIdentity: replacementDevice, geometryGeneration: 1, frameNumber: 4,
      refreshIntervalFrames: 4, candidates: frame1.candidates, clipFromWorld: IDENTITY, options,
    });
    if (!sceneChanged.refreshed || !deviceChanged.refreshed || !generationChanged.refreshed) {
      throw new Error('scene/device/geometry-generation changes failed to invalidate ranking cache');
    }
    cache.dispose();

    result.dataset.state = 'pass';
    result.textContent = [
      'PASS: real generated GLB → static importer → cluster adapter → selector/cache → current depth → Hi-Z indirect raster.',
      'Frame 0 center target hidden; frame 1 moves the large occluder to x=-1.4 while reusing ranking cache (age 1). Both red and green targets become visible.',
      'Direct and cached-selection paths produced byte-identical indirect arguments and color pixels on both frames.',
      'Scene identity, device identity, and geometryGeneration changes each forced a refresh.',
      'Limits: generated static shared-quad scene, identity clip matrix, WebGPU mock-independent GPU readback fixture; no viewer integration, broad asset guarantee, or performance claim.',
    ].join('\n');
  } catch (error) {
    result.dataset.state = 'fail';
    result.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    throw error;
  } finally {
    cache.dispose();
    if (pixelMapped) pixelReadback?.unmap();
    if (argsMapped) argsReadback?.unmap();
    for (const texture of textures) {
      try { texture.destroy(); } catch { /* already destroyed during successful run */ }
    }
    for (const buffer of resources) {
      try { buffer.destroy(); } catch { /* cleanup */ }
    }
  }
}
