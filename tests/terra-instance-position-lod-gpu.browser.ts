import {
  PerInstancePositionLodSelector,
} from '../src/terra/geometry/instance-position-lod.ts';
import type { SelectedPositionLod } from '../src/terra/geometry/mesh-lod-preparation.ts';
import {
  createPositionOnlyLodFixture,
  uploadLodGeometry,
  type PositionOnlyLodFixture,
} from './terra-viewer-position-lod-gpu.browser.ts';

const SHADER = `
struct InstanceUniforms {
  viewProjection: mat4x4f,
  model: mat4x4f,
  color: vec4f,
}
@group(0) @binding(0) var<uniform> instance: InstanceUniforms;

struct VertexOut {
  @builtin(position) clipPosition: vec4f,
  @location(0) color: vec3f,
}

@vertex
fn vs(@location(0) position: vec3f) -> VertexOut {
  var output: VertexOut;
  output.clipPosition = instance.viewProjection * instance.model * vec4f(position, 1.0);
  output.color = instance.color.rgb * clamp(0.78 + position.z * 0.45, 0.35, 1.0);
  return output;
}

@fragment
fn fs(input: VertexOut) -> @location(0) vec4f {
  return vec4f(input.color, 1.0);
}
`;

interface UploadedLod {
  readonly vertexBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly errorBound: number;
}

interface InstanceState {
  readonly name: string;
  readonly x: number;
  readonly color: readonly [number, number, number, number];
  readonly selector: PerInstancePositionLodSelector;
  readonly uniformBuffer: GPUBuffer;
  readonly uniformValues: Float32Array<ArrayBuffer>;
  readonly model: Float32Array;
  readonly modelView: Float32Array;
  selected: SelectedPositionLod | undefined;
  worldZ: number;
}

export interface InstancePositionLodGpuController {
  update(cameraZ: number, nearWorldZ: number): void;
  dispose(): void;
}

function identity(matrix: Float32Array): void {
  matrix.fill(0);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
}

function perspectiveZo(
  output: Float32Array,
  verticalFov: number,
  aspect: number,
  near: number,
  far: number,
): void {
  output.fill(0);
  const focal = 1 / Math.tan(verticalFov / 2);
  output[0] = focal / aspect;
  output[5] = focal;
  output[10] = far / (near - far);
  output[11] = -1;
  output[14] = far * near / (near - far);
}

function multiply4(out: Float32Array, a: Float32Array, b: Float32Array): void {
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      out[column * 4 + row] =
        a[row]! * b[column * 4]! +
        a[4 + row]! * b[column * 4 + 1]! +
        a[8 + row]! * b[column * 4 + 2]! +
        a[12 + row]! * b[column * 4 + 3]!;
    }
  }
}

function buildModelView(state: InstanceState, cameraZ: number): void {
  identity(state.model);
  state.model[12] = state.x;
  state.model[14] = state.worldZ;
  identity(state.modelView);
  state.modelView[12] = state.x;
  state.modelView[14] = state.worldZ - cameraZ;
}

function writeInstanceUniform(
  state: InstanceState,
  viewProjection: Float32Array,
): void {
  state.uniformValues.set(viewProjection, 0);
  state.uniformValues.set(state.model, 16);
  state.uniformValues.set(state.color, 32);
}

function selectAt(
  fixture: PositionOnlyLodFixture,
  selector: PerInstancePositionLodSelector,
  worldZ: number,
  cameraZ: number,
  x: number,
  pixelTolerance: number,
  viewportHeight: number,
): SelectedPositionLod {
  if (!fixture.preparation.prepared) throw new Error('fixture has no prepared/source-only LOD set');
  const modelView = new Float32Array(16);
  identity(modelView);
  modelView[12] = x;
  modelView[14] = worldZ - cameraZ;
  return selector.select(
    fixture.preparation.prepared,
    { center: [0, 0, 0], radius: 5 },
    modelView,
    {
      verticalFovRadians: Math.PI / 3,
      viewportHeightPixels: viewportHeight,
      nearPlane: 0.1,
    },
    { pixelTolerance },
  );
}

export interface InstancePositionLodGpuFixture {
  readonly fixture: PositionOnlyLodFixture;
  readonly pixelTolerance: number;
  readonly initialNear: SelectedPositionLod;
  readonly initialFar: SelectedPositionLod;
}

export function verifyInstancePositionLodScenarios(viewportHeight = 640): InstancePositionLodGpuFixture {
  const fixture = createPositionOnlyLodFixture(8);
  if (fixture.preparation.status !== 'prepared') {
    throw new Error('Generated source mesh did not produce LOD levels: ' + fixture.preparation.detail);
  }

  const nearCoarse = selectAt(fixture, new PerInstancePositionLodSelector(), -20, 0, -6, 1e9, viewportHeight);
  const farCoarse = selectAt(fixture, new PerInstancePositionLodSelector(), -90, 0, 6, 1e9, viewportHeight);
  const nearError = nearCoarse.selection.screenSpaceErrorBound;
  const farError = farCoarse.selection.screenSpaceErrorBound;
  if (!(nearError > farError && farError > 0 && Number.isFinite(nearError))) {
    throw new Error('Fixture did not produce a finite near/far coarse error interval.');
  }
  const pixelTolerance = Math.sqrt(nearError * farError);
  const initialNear = selectAt(
    fixture, new PerInstancePositionLodSelector(), -20, 0, -6, pixelTolerance, viewportHeight,
  );
  const initialFar = selectAt(
    fixture, new PerInstancePositionLodSelector(), -90, 0, 6, pixelTolerance, viewportHeight,
  );
  if (initialNear.level.triangleCount <= initialFar.level.triangleCount) {
    throw new Error('Two instances at different depths did not select different LOD levels.');
  }

  const cameraMoved = selectAt(
    fixture, new PerInstancePositionLodSelector(), -20, -12, -6, pixelTolerance, viewportHeight,
  );
  if (cameraMoved.selection.levelIndex !== 0 || cameraMoved.selection.nearPlaneUnbounded) {
    throw new Error('The nearby instance should select source detail before reaching the near-plane guard.');
  }
  const cameraAtNearPlane = selectAt(
    fixture, new PerInstancePositionLodSelector(), -20, -14, -6, pixelTolerance, viewportHeight,
  );
  if (cameraAtNearPlane.selection.levelIndex !== 0 || !cameraAtNearPlane.selection.nearPlaneUnbounded) {
    throw new Error('Moving the camera to the near-plane guard did not force source detail.');
  }
  const instanceMoved = selectAt(
    fixture, new PerInstancePositionLodSelector(), -4, 0, -6, pixelTolerance, viewportHeight,
  );
  if (instanceMoved.selection.levelIndex !== 0 || !instanceMoved.selection.nearPlaneUnbounded) {
    throw new Error('Moving an instance across the near plane did not force source-level selection.');
  }
  return { fixture, pixelTolerance, initialNear, initialFar };
}

export function createInstancePositionLodGpuDemo(
  device: GPUDevice,
  context: GPUCanvasContext,
  canvas: HTMLCanvasElement,
  status: HTMLElement,
  cameraControl: HTMLInputElement,
  nearTransformControl: HTMLInputElement,
): InstancePositionLodGpuController {
  const verified = verifyInstancePositionLodScenarios(canvas.height);
  const prepared = verified.fixture.preparation.prepared!;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  const shader = device.createShaderModule({ label: 'Per-instance LOD demo WGSL', code: SHADER });
  const pipeline = device.createRenderPipeline({
    label: 'Per-instance position LOD pipeline',
    layout: 'auto',
    vertex: {
      module: shader,
      entryPoint: 'vs',
      buffers: [{
        arrayStride: 12,
        attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
      }],
    },
    fragment: { module: shader, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });

  const allocatedBuffers: GPUBuffer[] = [];
  const uploaded: UploadedLod[] = [];
  let depthTexture: GPUTexture | undefined;
  let disposed = false;
  try {
    for (let index = 0; index < prepared.levels.length; index += 1) {
      const level = prepared.levels[index]!;
      const vertexBuffer = device.createBuffer({
        label: 'Shared LOD ' + index + ' positions',
        size: level.positions.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      allocatedBuffers.push(vertexBuffer);
      const indexBuffer = device.createBuffer({
        label: 'Shared LOD ' + index + ' indices',
        size: level.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      allocatedBuffers.push(indexBuffer);
      uploadLodGeometry(device, level, vertexBuffer, indexBuffer);
      uploaded.push({
        vertexBuffer,
        indexBuffer,
        indexCount: level.indices.length,
        triangleCount: level.triangleCount,
        errorBound: level.errorBound,
      });
    }

    const makeInstance = (
      name: string,
      x: number,
      worldZ: number,
      color: readonly [number, number, number, number],
    ): InstanceState => {
      const uniformBuffer = device.createBuffer({
        label: name + ' transform and color',
        size: 144,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      allocatedBuffers.push(uniformBuffer);
      return {
        name,
        x,
        color,
        selector: new PerInstancePositionLodSelector(),
        uniformBuffer,
        uniformValues: new Float32Array(36),
        model: new Float32Array(16),
        modelView: new Float32Array(16),
        selected: undefined,
        worldZ,
      };
    };
    const instances = [
      makeInstance('Near instance', -6, -20, [0.98, 0.55, 0.22, 1]),
      makeInstance('Far instance', 6, -90, [0.22, 0.67, 0.98, 1]),
    ];
    const layout = pipeline.getBindGroupLayout(0);
    const bindGroups = instances.map((instance) => device.createBindGroup({
      label: instance.name + ' uniform binding',
      layout,
      entries: [{ binding: 0, resource: { buffer: instance.uniformBuffer } }],
    }));
    depthTexture = device.createTexture({
      label: 'Per-instance LOD depth',
      size: [canvas.width, canvas.height, 1],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const depthView = depthTexture.createView();
    const projection = new Float32Array(16);
    const view = new Float32Array(16);
    const viewProjection = new Float32Array(16);
    const commands: GPUCommandBuffer[] = [null as unknown as GPUCommandBuffer];
    perspectiveZo(projection, Math.PI / 3, canvas.width / canvas.height, 0.1, 1000);

    const render = (cameraZ: number, nearWorldZ: number): void => {
      if (disposed) return;
      if (!Number.isFinite(cameraZ) || !Number.isFinite(nearWorldZ)) {
        throw new Error('camera and instance transform values must be finite');
      }
      identity(view);
      view[14] = -cameraZ;
      multiply4(viewProjection, projection, view);
      instances[0]!.worldZ = nearWorldZ;
      instances[1]!.worldZ = -90;
      for (let index = 0; index < instances.length; index += 1) {
        const instance = instances[index]!;
        buildModelView(instance, cameraZ);
        instance.selected = instance.selector.select(
          prepared,
          { center: [0, 0, 0], radius: 5 },
          instance.modelView,
          {
            verticalFovRadians: Math.PI / 3,
            viewportHeightPixels: canvas.height,
            nearPlane: 0.1,
          },
          { pixelTolerance: verified.pixelTolerance },
        );
        writeInstanceUniform(instance, viewProjection);
        device.queue.writeBuffer(instance.uniformBuffer, 0, instance.uniformValues);
      }

      const encoder = device.createCommandEncoder({ label: 'Per-instance indexed LOD draw' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0.035, g: 0.05, b: 0.075, a: 1 },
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
      for (let index = 0; index < instances.length; index += 1) {
        const selected = instances[index]!.selected!;
        const lod = uploaded[selected.selection.levelIndex];
        if (!lod) throw new Error('selected instance LOD level has no GPU buffers');
        pass.setBindGroup(0, bindGroups[index]!);
        pass.setVertexBuffer(0, lod.vertexBuffer);
        pass.setIndexBuffer(lod.indexBuffer, 'uint32');
        pass.drawIndexed(lod.indexCount);
      }
      pass.end();
      commands[0] = encoder.finish();
      device.queue.submit(commands);

      const near = instances[0]!.selected!;
      const far = instances[1]!.selected!;
      status.textContent =
        'PASS: two indexed draws share ' + uploaded.length +
        ' preuploaded LOD levels. Near: level ' + near.selection.levelIndex +
        ', ' + near.level.triangleCount + ' triangles, bound ' +
        near.level.errorBound.toFixed(4) + ' object units, ' +
        near.selection.screenSpaceErrorBound.toFixed(2) + ' px' +
        (near.selection.nearPlaneUnbounded ? ' (near-plane guard)' : '') +
        '. Far: level ' + far.selection.levelIndex + ', ' +
        far.level.triangleCount + ' triangles, bound ' +
        far.level.errorBound.toFixed(4) + ' object units, ' +
        far.selection.screenSpaceErrorBound.toFixed(2) + ' px. ' +
        'Camera Z ' + cameraZ.toFixed(1) + ', near instance world Z ' + nearWorldZ.toFixed(1) +
        '. CPU fixture checks passed: distinct per-instance levels, camera-motion near-plane fallback, and transform near-plane fallback.';
      status.dataset.state = 'pass';
      status.dataset.nearLevel = String(near.selection.levelIndex);
      status.dataset.farLevel = String(far.selection.levelIndex);
      status.dataset.nearPlane = String(near.selection.nearPlaneUnbounded);
    };

    const onCamera = (): void => render(Number(cameraControl.value), Number(nearTransformControl.value));
    const onTransform = (): void => render(Number(cameraControl.value), Number(nearTransformControl.value));
    cameraControl.addEventListener('input', onCamera);
    nearTransformControl.addEventListener('input', onTransform);
    render(Number(cameraControl.value), Number(nearTransformControl.value));

    return {
      update(cameraZ, nearWorldZ) {
        cameraControl.value = String(cameraZ);
        nearTransformControl.value = String(nearWorldZ);
        render(cameraZ, nearWorldZ);
      },
      dispose() {
        if (disposed) return;
        disposed = true;
        cameraControl.removeEventListener('input', onCamera);
        nearTransformControl.removeEventListener('input', onTransform);
        for (const buffer of allocatedBuffers) buffer.destroy();
        depthTexture?.destroy();
      },
    };
  } catch (error) {
    for (const buffer of allocatedBuffers) buffer.destroy();
    depthTexture?.destroy();
    throw error;
  }
}
