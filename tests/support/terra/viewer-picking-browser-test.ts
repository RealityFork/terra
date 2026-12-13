import { VIEWER_VERTEX_LAYOUT } from '../../../src/terra/viewer/geometry/viewer-vertex-layout.ts';
import { mat4 } from '../../../src/math.ts';
import { bindCanvasClickWithoutDrag } from '../../../src/terra/interaction/canvas-click.ts';
import { createCursorWorldRay, invertWebGpuViewProjection } from '../../../src/terra/interaction/cursor-ray.ts';
import { pickStaticScene, type StaticRayPickObject } from '../../../src/terra/interaction/scene-ray-picking.ts';
import { terraViewerShader } from '../../../src/terra/viewer/materials/viewer-shader.ts';
import { identityMaterialUvs } from './fixtures/viewer-material.ts';

const canvasElement = document.querySelector<HTMLCanvasElement>('#pick-canvas');
const outputElement = document.querySelector<HTMLPreElement>('#pick-status');
if (!canvasElement || !outputElement) throw new Error('Viewer picking test page is missing required elements.');
const canvas: HTMLCanvasElement = canvasElement;
const output: HTMLPreElement = outputElement;

function check(condition: boolean, message: string): void {
  if (!condition) throw new Error(message);
}

function expectNear(actual: number, expected: number, tolerance: number, label: string): void {
  if (Math.abs(actual - expected) > tolerance) {
    throw new Error(label + ': expected ' + expected + ', got ' + actual);
  }
}

function writeBuffer(device: GPUDevice, buffer: GPUBuffer, values: Float32Array): void {
  device.queue.writeBuffer(buffer, 0, values.buffer as ArrayBuffer, values.byteOffset, values.byteLength);
}

function makeModelUniforms(reflectX: boolean): Float32Array {
  const values = new Float32Array(36);
  values[0] = reflectX ? -1 : 1;
  values[5] = 1;
  values[10] = 1;
  values[15] = 1;
  values[16] = 1;
  values[21] = 1;
  values[26] = 1;
  values[31] = 1;
  values[32] = reflectX ? -1 : 1;
  return values;
}

function makeVertices(): Float32Array {
  const corners = [[-1, -1, 0], [3, -1, 0], [-1, 3, 0]];
  const values: number[] = [];
  for (const position of corners) {
    values.push(...position, 0, 0, 1, 0.5, 0.5, 1, 0, 0, 1, 1, 1, 1, 1);
  }
  return new Float32Array(values);
}

async function testViewerShaderMirroredCulling(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is not available for the mirrored culling check.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No GPU adapter is available for the mirrored culling check.');
  const device = await adapter.requestDevice();
  const resources: Array<{ destroy(): void }> = [];
  try {
    device.pushErrorScope('validation');
    const shader = device.createShaderModule({
      label: 'exact Terra viewer WGSL for mirrored picking culling test',
      code: terraViewerShader,
    });
    const compilationPromise = shader.getCompilationInfo();
    const sceneLayout = device.createBindGroupLayout({
      label: 'viewer picking GPU check scene and SH uniforms',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 112 } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
      ],
    });
    const materialLayout = device.createBindGroupLayout({
      label: 'viewer picking GPU check material',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 8, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 10, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const modelLayout = device.createBindGroupLayout({
      label: 'viewer picking GPU check model',
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 144 } }],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, materialLayout, modelLayout] });
    const createPipeline = (frontFace: GPUFrontFace): GPURenderPipeline => device.createRenderPipeline({
      label: 'viewer shader mirrored triangle frontFace ' + frontFace,
      layout: pipelineLayout,
      vertex: {
        module: shader,
        entryPoint: 'vertexMain',
        buffers: [VIEWER_VERTEX_LAYOUT],
      },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', frontFace, cullMode: 'back' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const viewerMirroredPipeline = createPipeline('cw');
    const wrongWindingPipeline = createPipeline('ccw');
    const setupErrorPromise = device.popErrorScope();
    const [compilation, setupError] = await Promise.all([compilationPromise, setupErrorPromise]);
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    check(shaderErrors.length === 0, 'Viewer shader compilation failed: ' + shaderErrors.map((entry) => entry.message).join(' | '));
    check(!setupError, 'Viewer mirrored culling pipeline validation failed: ' + (setupError?.message ?? ''));

    const sceneBuffer = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const diffuseBuffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const materialBuffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const modelBuffer = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const vertexBuffer = device.createBuffer({ size: 3 * VIEWER_VERTEX_LAYOUT.arrayStride, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    const colorTexture = device.createTexture({
      label: 'viewer picking white fallback texture',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const normalTexture = device.createTexture({
      label: 'viewer picking neutral normal fallback texture',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const target = device.createTexture({
      label: 'viewer picking mirrored raster readback color',
      size: [1, 1, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const depth = device.createTexture({
      label: 'viewer picking mirrored raster readback depth',
      size: [1, 1, 1],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const readback = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const sampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' });
    resources.push(
      sceneBuffer, diffuseBuffer, materialBuffer, modelBuffer, vertexBuffer,
      colorTexture, normalTexture, target, depth, readback,
    );

    const sceneValues = new Float32Array(28);
    sceneValues[0] = 1; sceneValues[5] = 1; sceneValues[10] = 1; sceneValues[15] = 1;
    sceneValues.set([0, 0, 2, 1], 16);
    sceneValues.set([0, 0, 2, 0], 20);
    sceneValues.set([0, 0, 0, 0], 24);
    writeBuffer(device, sceneBuffer, sceneValues);
    device.queue.writeBuffer(diffuseBuffer, 0, new Float32Array(40));
    writeBuffer(device, materialBuffer, new Float32Array([
      1, 1, 1, 1,
      0.4, 0.1, 0.05, 1,
      0, 1, 0, 0,
      0, 0.5, 0, 0,
      ...identityMaterialUvs,
    ]));
    writeBuffer(device, modelBuffer, makeModelUniforms(true));
    writeBuffer(device, vertexBuffer, makeVertices());
    device.queue.writeTexture({ texture: colorTexture }, new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4 }, { width: 1, height: 1 });
    device.queue.writeTexture({ texture: normalTexture }, new Uint8Array([128, 128, 255, 255]),
      { bytesPerRow: 4 }, { width: 1, height: 1 });

    const sceneGroup = device.createBindGroup({
      layout: sceneLayout,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer } },
        { binding: 1, resource: { buffer: diffuseBuffer } },
      ],
    });
    const materialGroup = device.createBindGroup({
      layout: materialLayout,
      entries: [
        { binding: 0, resource: { buffer: materialBuffer } },
        { binding: 1, resource: colorTexture.createView() },
        { binding: 2, resource: sampler },
        { binding: 3, resource: colorTexture.createView() },
        { binding: 4, resource: sampler },
        { binding: 5, resource: colorTexture.createView() },
        { binding: 6, resource: sampler },
        { binding: 7, resource: normalTexture.createView() },
        { binding: 8, resource: sampler },
        { binding: 9, resource: colorTexture.createView() },
        { binding: 10, resource: sampler },
      ],
    });
    const reflectedModelGroup = device.createBindGroup({
      layout: modelLayout,
      entries: [{ binding: 0, resource: { buffer: modelBuffer } }],
    });

    async function readPipeline(pipeline: GPURenderPipeline): Promise<number[]> {
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder({ label: 'viewer shader mirrored front-face check' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: target.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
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
      pass.setBindGroup(1, materialGroup);
      pass.setBindGroup(2, reflectedModelGroup);
      pass.setVertexBuffer(0, vertexBuffer);
      pass.draw(3);
      pass.end();
      encoder.copyTextureToBuffer({ texture: target }, { buffer: readback, bytesPerRow: 256 }, { width: 1, height: 1 });
      device.queue.submit([encoder.finish()]);
      const errorPromise = device.popErrorScope();
      const validationError = await errorPromise;
      check(!validationError, 'Viewer shader draw validation failed: ' + (validationError?.message ?? ''));
      await device.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(readback.getMappedRange()).slice();
      readback.unmap();
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const channel = (offset: number): number => {
        const bits = view.getUint16(offset, true);
        const sign = bits & 0x8000 ? -1 : 1;
        const exponent = (bits >>> 10) & 0x1f;
        const fraction = bits & 0x03ff;
        if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
        if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : NaN;
        return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
      };
      return [channel(0), channel(2), channel(4), channel(6)];
    }

    const correctlyWoundPixel = await readPipeline(viewerMirroredPipeline);
    const incorrectlyWoundPixel = await readPipeline(wrongWindingPipeline);
    check(correctlyWoundPixel[0]! > 0.35, 'Viewer CW pipeline culled a triangle that the mirrored viewer instance should show: ' + correctlyWoundPixel);
    check(incorrectlyWoundPixel[0]! < 0.01, 'Viewer CCW pipeline unexpectedly rendered the reflected triangle: ' + incorrectlyWoundPixel);
    return 'PASS viewer WGSL raster culling: mirrored frontFace=cw pixel=' +
      correctlyWoundPixel.slice(0, 3).map((value) => value.toFixed(3)).join(',') +
      '; unmirrored frontFace=ccw clear=' + incorrectlyWoundPixel.slice(0, 3).map((value) => value.toFixed(3)).join(',');
  } finally {
    for (const resource of resources) {
      try { resource.destroy(); } catch {}
    }
    device.destroy();
  }
}

async function run(): Promise<void> {
  try {
    const positions = new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]);
    // Source primitive is non-indexed; the viewer parser supplies this sequential stream.
    const sequentialIndices = new Uint32Array([0, 1, 2]);
    const mirroredNear = new Float32Array([
      -1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]);
    const translatedFar = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, -2, 1,
    ]);
    const objects: StaticRayPickObject[] = [
      { id: 'node-near/mesh-1/primitive-0', positions, indices: sequentialIndices, worldMatrix: mirroredNear, doubleSided: false, frontFace: 'cw' },
      { id: 'node-far/mesh-1/primitive-0', positions, indices: sequentialIndices, worldMatrix: translatedFar, doubleSided: false, frontFace: 'ccw' },
    ];
    const projection = mat4.create();
    const view = mat4.create();
    const viewProjection = mat4.create();
    mat4.perspectiveZO(projection, Math.PI / 2, 1, 0.1, 100);
    mat4.lookAt(view, new Float32Array([0, 0, 5]), new Float32Array([0, 0, 0]), [0, 1, 0]);
    mat4.multiply(viewProjection, projection, view);
    const inverseViewProjection = invertWebGpuViewProjection(viewProjection);
    const canvasRect = canvas.getBoundingClientRect();
    const center = [canvasRect.left + canvasRect.width * 0.5, canvasRect.top + canvasRect.height * 0.5] as const;
    const hits: Array<{ objectId: string; distance: number; point: readonly [number, number, number] }> = [];
    const release = bindCanvasClickWithoutDrag(canvas, (event) => {
      const rect = canvas.getBoundingClientRect();
      const hit = pickStaticScene({
        cursor: [event.clientX, event.clientY],
        viewport: { x: rect.left, y: rect.top, width: rect.width, height: rect.height },
        inverseViewProjection,
        objects,
      });
      if (hit) hits.push(hit);
    }, { movementThreshold: 5 });

    try {
      const down = new PointerEvent('pointerdown', {
        bubbles: true, cancelable: true, pointerId: 1, pointerType: 'mouse', isPrimary: true, button: 0,
        clientX: center[0], clientY: center[1],
      });
      const up = new PointerEvent('pointerup', {
        bubbles: true, cancelable: true, pointerId: 1, pointerType: 'mouse', isPrimary: true, button: 0,
        clientX: center[0], clientY: center[1],
      });
      canvas.dispatchEvent(down);
      canvas.dispatchEvent(up);
      check(hits.length === 1, 'A stationary mouse click should produce one CPU pick.');
      check(hits[0]!.objectId === 'node-near/mesh-1/primitive-0', 'Nearest transformed instance should win: ' + hits[0]!.objectId);
      expectNear(hits[0]!.distance, 4.9, 0.01, 'near-plane ray distance to the near instance');
      expectNear(hits[0]!.point[2], 0, 0.001, 'near instance world-space hit z');
      report('PASS centered click picks nearest mirrored instance at world z=0; distance=' + hits[0]!.distance.toFixed(3));

      const dragStart = new PointerEvent('pointerdown', {
        bubbles: true, cancelable: true, pointerId: 2, pointerType: 'mouse', isPrimary: true, button: 0,
        clientX: center[0], clientY: center[1],
      });
      const dragMove = new PointerEvent('pointermove', {
        bubbles: true, cancelable: true, pointerId: 2, pointerType: 'mouse', isPrimary: true, buttons: 1,
        clientX: center[0] + 18, clientY: center[1],
      });
      const dragEnd = new PointerEvent('pointerup', {
        bubbles: true, cancelable: true, pointerId: 2, pointerType: 'mouse', isPrimary: true, button: 0,
        clientX: center[0] + 18, clientY: center[1],
      });
      canvas.dispatchEvent(dragStart);
      canvas.dispatchEvent(dragMove);
      canvas.dispatchEvent(dragEnd);
      check(hits.length === 1, 'A pointer drag must not trigger picking.');
      report('PASS drag over 5 CSS pixels does not pick');

      const touchDown = new PointerEvent('pointerdown', {
        bubbles: true, cancelable: true, pointerId: 3, pointerType: 'touch', isPrimary: true, button: 0,
        clientX: center[0], clientY: center[1],
      });
      const touchUp = new PointerEvent('pointerup', {
        bubbles: true, cancelable: true, pointerId: 3, pointerType: 'touch', isPrimary: true, button: 0,
        clientX: center[0], clientY: center[1],
      });
      canvas.dispatchEvent(touchDown);
      canvas.dispatchEvent(touchUp);
      check(hits.length === 2, 'An unmoved touch tap should pick like a click.');
      check(!touchDown.defaultPrevented && !touchUp.defaultPrevented, 'Picking must not prevent touch defaults.');
      report('PASS touch tap picks without preventDefault/stopPropagation');

      const centerRay = createCursorWorldRay({
        cursor: [center[0], center[1]],
        viewport: { x: canvasRect.left, y: canvasRect.top, width: canvasRect.width, height: canvasRect.height },
        inverseViewProjection,
      });
      check(centerRay.direction[2] < 0, 'WebGPU inverse view-projection should create a forward camera ray.');
      report('PASS WebGPU ZO inverse view-projection points from the near plane into the scene');

      release();
    } finally {
      release();
    }

    report(await testViewerShaderMirroredCulling());
    output.dataset.state = 'pass';
    output.textContent = 'PASS\n' + reports.join('\n') +
      '\nLimits: MASK/BLEND hits are geometric only (alpha is not tested); skin/morph deformation is unsupported; no BVH; CPU picking is O(V + T) per click.';
  } catch (error) {
    output.dataset.state = 'fail';
    output.textContent = 'FAIL\n' + (error instanceof Error ? error.message : String(error)) +
      '\nCompleted checks:\n' + reports.join('\n');
  }
}

const reports: string[] = [];
function report(message: string): void {
  reports.push(message);
}

void run();
