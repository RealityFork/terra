import {
  prepareViewerPositionOnlyLods,
  type ViewerPositionLodPreparation,
} from '../src/terra/viewer/geometry/viewer-position-lod.ts';
import { selectPreparedPositionLod } from '../src/terra/geometry/mesh-lod-preparation.ts';

/** These fixtures own the arrays. Upload the exact view, including its byte offset. */
export function uploadLodGeometry(
  device: GPUDevice, level: { positions: Float32Array; indices: Uint32Array },
  vertexBuffer: GPUBuffer, indexBuffer: GPUBuffer,
): void {
  const { positions, indices } = level;
  if (!(positions.buffer instanceof ArrayBuffer) || !(indices.buffer instanceof ArrayBuffer)) {
    throw new Error('Expected locally prepared LOD geometry');
  }
  device.queue.writeBuffer(vertexBuffer, 0, positions.buffer, positions.byteOffset, positions.byteLength);
  device.queue.writeBuffer(indexBuffer, 0, indices.buffer, indices.byteOffset, indices.byteLength);
}

const BUFFER_VERTEX = 0x20;
const BUFFER_INDEX = 0x10;
const BUFFER_UNIFORM = 0x40;
const BUFFER_COPY_DST = 0x08;

export interface PositionOnlyLodFixture {
  readonly primitive: {
    readonly mode: 4;
    readonly positions: Float32Array;
    readonly indices: Uint32Array;
    readonly normals: null;
    readonly attributes: { readonly POSITION: { readonly count: number; readonly componentsPerElement: 3 } };
  };
  readonly preparation: ViewerPositionLodPreparation;
}

export interface PositionOnlyLodGpuDemoController {
  readonly preparedLevelCount: number;
  readonly sourceTriangleCount: number;
  updateDistance(distance: number): void;
  dispose(): void;
}

function createGrid(size: number) {
  const positions = new Float32Array(size * size * 3);
  const indices: number[] = [];
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const vertex = y * size + x;
      positions[vertex * 3] = x - (size - 1) / 2;
      positions[vertex * 3 + 1] = y - (size - 1) / 2;
      positions[vertex * 3 + 2] = 0.3 * Math.sin(x * 0.8) * Math.cos(y * 0.7);
    }
  }
  for (let y = 0; y < size - 1; y += 1) {
    for (let x = 0; x < size - 1; x += 1) {
      const a = y * size + x, b = a + 1, d = a + size, c = d + 1;
      indices.push(a, b, c, a, c, d);
    }
  }
  return {
    mode: 4 as const,
    positions,
    indices: new Uint32Array(indices),
    normals: null,
    attributes: { POSITION: { count: size * size, componentsPerElement: 3 as const } },
  };
}

export function createPositionOnlyLodFixture(size = 8, targets?: readonly number[]): PositionOnlyLodFixture {
  const primitive = createGrid(size);
  const triangleCount = primitive.indices.length / 3;
  const requestedTargets = targets ?? [
    Math.floor(triangleCount * 0.72),
    Math.floor(triangleCount * 0.5),
    Math.floor(triangleCount * 0.25),
  ];
  const preparation = prepareViewerPositionOnlyLods(primitive, {
    isStatic: true,
    hasSkin: false,
    hasMorphTargets: false,
  }, requestedTargets);
  return { primitive, preparation };
}

export interface PositionOnlyLodSelectionReport {
  readonly levelIndex: number;
  readonly triangleCount: number;
  readonly screenError: number;
  readonly pixelTolerance: number;
}

export function selectFixtureLevel(
  fixture: PositionOnlyLodFixture,
  distance: number,
  pixelTolerance: number,
  viewportHeight: number,
): PositionOnlyLodSelectionReport {
  if (!Number.isFinite(distance) || distance <= 0) throw new Error('camera distance must be finite and positive');
  if (!Number.isFinite(pixelTolerance) || pixelTolerance < 0) throw new Error('pixel tolerance must be finite and nonnegative');
  if (fixture.preparation.prepared === null) throw new Error('fixture has no structurally usable source level');
  const prepared = fixture.preparation.prepared;
  const radius = Math.hypot(3.5, 3.5, 0.3);
  const selected = selectPreparedPositionLod(prepared, {
    centerX: 0, centerY: 0, centerDepth: distance, radius,
  }, {
    verticalFovRadians: Math.PI / 3,
    viewportHeightPixels: viewportHeight,
    nearPlane: 0.1,
    conservativeMaxStretch: 1,
  }, { pixelTolerance });
  return {
    levelIndex: selected.selection.levelIndex,
    triangleCount: selected.level.triangleCount,
    screenError: selected.selection.screenSpaceErrorBound,
    pixelTolerance,
  };
}

interface UploadedLevel {
  readonly vertex: GPUBuffer;
  readonly index: GPUBuffer;
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly errorBound: number;
}

const SHADER = `
struct Camera { values: vec4f }
@group(0) @binding(0) var<uniform> camera: Camera;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) height: f32,
}

@vertex
fn vs(@location(0) position: vec3f) -> VertexOut {
  let distance = camera.values.x;
  let aspect = camera.values.y;
  let focal = camera.values.z;
  let far = camera.values.w;
  let depth = max(distance - position.z, 0.1);
  let clipDepth = (far / (far - 0.1)) * depth - (far * 0.1 / (far - 0.1));
  var out: VertexOut;
  out.position = vec4f(position.x * focal / aspect, position.y * focal, clipDepth, depth);
  out.height = position.z;
  return out;
}

@fragment
fn fs(input: VertexOut) -> @location(0) vec4f {
  let shade = clamp(0.52 + input.height * 0.7, 0.2, 0.85);
  return vec4f(0.20 * shade, 0.55 * shade, 0.83 * shade, 1.0);
}
`;

export function createPositionOnlyLodGpuDemo(
  device: GPUDevice,
  context: GPUCanvasContext,
  canvas: HTMLCanvasElement,
  status: HTMLElement,
  distanceControl: HTMLInputElement,
  pixelTolerance: number,
  fixture = createPositionOnlyLodFixture(),
): PositionOnlyLodGpuDemoController {
  if (fixture.preparation.prepared === null) throw new Error('LOD fixture has no usable source geometry');
  const prepared = fixture.preparation.prepared;
  const format = globalThis.navigator?.gpu?.getPreferredCanvasFormat?.() ?? 'bgra8unorm';
  context.configure({ device, format, alphaMode: 'opaque' });
  const shader = device.createShaderModule({ code: SHADER });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shader, entryPoint: 'vs', buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
    fragment: { module: shader, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'back' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const bindGroupLayout = pipeline.getBindGroupLayout(0);
  const cameraBuffer = device.createBuffer({ size: 16, usage: BUFFER_UNIFORM | BUFFER_COPY_DST, label: 'LOD camera parameters' });
  const bindGroup = device.createBindGroup({
    layout: bindGroupLayout,
    entries: [{ binding: 0, resource: { buffer: cameraBuffer } }],
  });

  // Every level is uploaded once, before the first draw. Distance changes only
  // select a pre-existing pair of buffers and update the fixed camera uniform.
  const uploaded: UploadedLevel[] = prepared.levels.map((level, index) => {
    const vertex = device.createBuffer({
      size: Math.max(4, level.positions.byteLength),
      usage: BUFFER_VERTEX | BUFFER_COPY_DST,
      label: 'LOD level ' + index + ' positions',
    });
    const indexBuffer = device.createBuffer({
      size: Math.max(4, level.indices.byteLength),
      usage: BUFFER_INDEX | BUFFER_COPY_DST,
      label: 'LOD level ' + index + ' indices',
    });
    uploadLodGeometry(device, level, vertex, indexBuffer);
    return {
      vertex,
      index: indexBuffer,
      indexCount: level.indices.length,
      triangleCount: level.triangleCount,
      errorBound: level.errorBound,
    };
  });

  const depthTexture = device.createTexture({
    size: [canvas.width, canvas.height, 1],
    format: 'depth24plus',
    usage: 0x10,
    label: 'LOD depth buffer',
  });
  const depthView = depthTexture.createView();
  let disposed = false;
  let frameCount = 0;
  const cameraValues = new Float32Array(4);
  const commandBuffers: GPUCommandBuffer[] = [null as unknown as GPUCommandBuffer];

  const render = (distance: number): void => {
    if (disposed) return;
    const selection = selectFixtureLevel(fixture, distance, pixelTolerance, canvas.height);
    const level = uploaded[selection.levelIndex];
    if (!level) throw new Error('selected LOD level is not uploaded');
    const aspect = canvas.width / Math.max(1, canvas.height);
    const focal = 1 / Math.tan(Math.PI / 6);
    cameraValues[0] = distance;
    cameraValues[1] = aspect;
    cameraValues[2] = focal;
    cameraValues[3] = 1000;
    device.queue.writeBuffer(cameraBuffer, 0, cameraValues);
    const encoder = device.createCommandEncoder({ label: 'position-only LOD draw' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.035, g: 0.055, b: 0.08, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depthView,
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.setVertexBuffer(0, level.vertex);
    pass.setIndexBuffer(level.index, 'uint32');
    pass.drawIndexed(level.indexCount);
    pass.end();
    commandBuffers[0] = encoder.finish();
    device.queue.submit(commandBuffers);
    frameCount += 1;
    status.textContent =
      'PASS: indexed GPU draw · distance ' + distance.toFixed(1) +
      ' · level ' + selection.levelIndex + '/' + (uploaded.length - 1) +
      ' · ' + selection.triangleCount + '/' + fixture.primitive.indices.length / 3 +
      ' triangles · bound ' + uploaded[selection.levelIndex]!.errorBound.toFixed(4) +
      ' object units · projected bound ' + selection.screenError.toFixed(2) +
      '/' + pixelTolerance.toFixed(2) + ' px · draws ' + frameCount +
      ' · GPU buffers allocated once: ' + uploaded.length * 2 + ' geometry + 1 uniform';
    status.dataset.state = 'pass';
    status.dataset.level = String(selection.levelIndex);
    status.dataset.triangles = String(selection.triangleCount);
  };

  const updateDistance = (distance: number): void => {
    distanceControl.value = String(distance);
    render(distance);
  };
  const onInput = (): void => render(Number(distanceControl.value));
  distanceControl.addEventListener('input', onInput);
  render(Number(distanceControl.value));

  return {
    preparedLevelCount: uploaded.length,
    sourceTriangleCount: fixture.primitive.indices.length / 3,
    updateDistance,
    dispose() {
      if (disposed) return;
      disposed = true;
      distanceControl.removeEventListener('input', onInput);
      for (const level of uploaded) { level.vertex.destroy(); level.index.destroy(); }
      cameraBuffer.destroy();
      depthTexture.destroy();
    },
  };
}
