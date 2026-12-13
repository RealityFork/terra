import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import {
  prepareAttributeAwareLods,
  type PreparedAttributeAwareLodLevel,
  type PreparedAttributeAwareLodSet,
} from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import type { PreparedPositionLodSet, SelectedPositionLod } from '../src/terra/geometry/mesh-lod-preparation.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';

const SHADER = `
struct Instance { view: vec4f, depth: vec4f }
@group(0) @binding(0) var<uniform> instance: Instance;
@group(0) @binding(1) var checkerTexture: texture_2d<f32>;
@group(0) @binding(2) var checkerSampler: sampler;

struct VertexOut {
  @builtin(position) clipPosition: vec4f,
  @location(0) normal: vec3f,
  @location(1) uv: vec2f,
  @location(2) color: vec4f,
}
@vertex
fn vs(
  @location(0) position: vec3f,
  @location(1) normal: vec3f,
  @location(2) uv: vec2f,
  @location(3) color: vec4f,
) -> VertexOut {
  let cameraDistance = instance.view.x;
  let modelX = instance.view.y;
  let aspect = instance.view.z;
  let focal = instance.view.w;
  let farPlane = instance.depth.x;
  let nearPlane = instance.depth.y;
  let viewDepth = max(cameraDistance - position.z, nearPlane * 0.01);
  let clipDepth = farPlane / (farPlane - nearPlane) * viewDepth -
                  farPlane * nearPlane / (farPlane - nearPlane);
  var output: VertexOut;
  output.clipPosition = vec4f((position.x + modelX) * focal / aspect, position.y * focal, clipDepth, viewDepth);
  output.normal = normalize(normal);
  output.uv = uv * 7.0;
  output.color = color;
  return output;
}
@fragment
fn fs(input: VertexOut) -> @location(0) vec4f {
  let texel = textureSample(checkerTexture, checkerSampler, input.uv);
  let lambert = max(dot(normalize(input.normal), normalize(vec3f(-0.35, 0.45, 1.0))), 0.0);
  return vec4f(texel.rgb * input.color.rgb * (0.28 + 0.72 * lambert), input.color.a);
}
`;

export interface AttributeAwareInstanceLodGpuController {
  updateDistances(nearDistance: number, farDistance: number): void;
  dispose(): void;
}

interface UploadedLevel {
  readonly vertex: GPUBuffer;
  readonly index: GPUBuffer;
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly errorBound: number;
}

interface InstanceState {
  readonly name: string;
  readonly selector: PerInstancePositionLodSelector;
  readonly uniform: GPUBuffer;
  readonly values: Float32Array;
  readonly bindGroup: GPUBindGroup;
  selected: SelectedPositionLod | undefined;
}

export interface AttributeAwareUploadedLevelStatus {
  readonly triangleCount: number;
  readonly errorBound: number;
}

export function createAttributeAwareUploadedLevelStatus(
  level: PreparedAttributeAwareLodLevel,
): AttributeAwareUploadedLevelStatus {
  if (!Number.isSafeInteger(level.triangleCount) || level.triangleCount < 1 ||
      !Number.isFinite(level.objectSpaceErrorBound) || level.objectSpaceErrorBound < 0) {
    throw new Error('prepared attribute-aware level has invalid status metadata');
  }
  return {
    triangleCount: level.triangleCount,
    errorBound: level.objectSpaceErrorBound,
  };
}

export function formatAttributeAwareUploadedLevelStatus(
  label: string,
  levelIndex: number,
  level: AttributeAwareUploadedLevelStatus,
  screenErrorPixels: number,
  nearPlaneUnbounded: boolean,
): string {
  if (!Number.isSafeInteger(levelIndex) || levelIndex < 0 ||
      !Number.isSafeInteger(level.triangleCount) || level.triangleCount < 1 ||
      !Number.isFinite(level.errorBound) || level.errorBound < 0 ||
      (Number.isNaN(screenErrorPixels) || screenErrorPixels < 0)) {
    throw new Error('cannot format invalid attribute-aware LOD status values');
  }
  return label + ': level ' + levelIndex + ', ' +
    level.triangleCount + ' triangles, error ' + level.errorBound.toPrecision(5) +
    ' object units, screen bound ' + screenErrorPixels.toPrecision(4) + ' px' +
    (nearPlaneUnbounded ? ' (near-plane forced source)' : '');
}

export interface AttributeAwareInstanceLodScenario {
  readonly source: PreparedAttributeAwareLodSet;
  readonly prepared: PreparedPositionLodSet;
  readonly radius: number;
  readonly pixelTolerance: number;
  readonly nearSelection: SelectedPositionLod;
  readonly farSelection: SelectedPositionLod;
  readonly nearPlaneSelection: SelectedPositionLod;
}

function radiusOf(positions: Float32Array): number {
  let radius = 0;
  for (let offset = 0; offset < positions.length; offset += 3) {
    radius = Math.max(radius, Math.hypot(positions[offset]!, positions[offset + 1]!, positions[offset + 2]!));
  }
  if (!Number.isFinite(radius) || radius <= 0) throw new Error('generated source has an invalid bounding radius');
  return radius;
}

function modelView(distance: number, xOffset: number): Float32Array {
  const matrix = new Float32Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  matrix[12] = xOffset;
  matrix[14] = -distance;
  return matrix;
}

function selectAt(
  prepared: PreparedPositionLodSet,
  sphereRadius: number,
  distance: number,
  pixelTolerance: number,
  viewportHeight: number,
  centerNdcX: number,
): SelectedPositionLod {
  const aspect = 1100 / Math.max(1, viewportHeight);
  const focal = 1 / Math.tan(Math.PI / 6);
  const worldX = centerNdcX * distance * aspect / focal;
  return new PerInstancePositionLodSelector().select(
    prepared,
    { center: [0, 0, 0], radius: sphereRadius },
    modelView(distance, worldX),
    { verticalFovRadians: Math.PI / 3, viewportHeightPixels: viewportHeight, nearPlane: 0.1 },
    { pixelTolerance },
  );
}

function findSeparationTolerance(prepared: PreparedPositionLodSet, radius: number, height: number): number {
  for (let tolerance = 0.1; tolerance <= 1000; tolerance *= 1.5) {
    const near = selectAt(prepared, radius, 18, tolerance, height, -0.43);
    const far = selectAt(prepared, radius, 60, tolerance, height, 0.43);
    if (near.selection.levelIndex < far.selection.levelIndex) return tolerance;
  }
  throw new Error('fixture did not yield a near/far LOD level difference');
}

export function verifyAttributeAwareInstanceLodScenario(viewportHeight = 560): AttributeAwareInstanceLodScenario {
  const fixture = createAttributeAwareLodFixture(12);
  const source = prepareAttributeAwareLods(fixture.input, { targetTriangleCounts: [180, 120, 60] });
  if (source.status !== 'prepared' || source.levels.length < 2) {
    throw new Error('attribute-aware fixture failed to prepare a reduced level');
  }
  const prepared = adaptAttributeAwareLodSet(source);
  const radius = radiusOf(fixture.input.positions);
  const pixelTolerance = findSeparationTolerance(prepared, radius, viewportHeight);
  const nearSelection = selectAt(prepared, radius, 18, pixelTolerance, viewportHeight, -0.43);
  const farSelection = selectAt(prepared, radius, 60, pixelTolerance, viewportHeight, 0.43);
  if (nearSelection.selection.levelIndex >= farSelection.selection.levelIndex) {
    throw new Error('near/far instances did not select progressively coarser levels');
  }
  const nearPlaneSelection = selectAt(prepared, radius, 2, pixelTolerance, viewportHeight, -0.43);
  if (nearPlaneSelection.selection.levelIndex !== 0 || !nearPlaneSelection.selection.nearPlaneUnbounded) {
    throw new Error('near-plane crossing did not force the source level');
  }
  return { source, prepared, radius, pixelTolerance, nearSelection, farSelection, nearPlaneSelection };
}

function interleave(level: PreparedAttributeAwareLodSet['levels'][number]): Float32Array {
  const { positions } = level;
  const normal = level.attributes.NORMAL;
  const uv = level.attributes.TEXCOORD_0;
  const color = level.attributes.COLOR_0;
  if (!normal || !uv || !color) throw new Error('prepared level is missing NORMAL/TEXCOORD_0/COLOR_0');
  const vertexCount = positions.length / 3;
  const vertices = new Float32Array(vertexCount * 12);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const p = vertex * 3, t = vertex * 2, c = vertex * 4, out = vertex * 12;
    vertices.set(positions.subarray(p, p + 3), out);
    vertices.set(normal.subarray(p, p + 3), out + 3);
    vertices.set(uv.subarray(t, t + 2), out + 6);
    vertices.set(color.subarray(c, c + 4), out + 8);
  }
  return vertices;
}

function createChecker(device: GPUDevice): GPUTexture {
  const size = 16, data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y += 1) for (let x = 0; x < size; x += 1) {
    const light = ((x >> 1) + (y >> 1)) % 2 === 0;
    const offset = (y * size + x) * 4;
    data[offset] = light ? 238 : 38;
    data[offset + 1] = light ? 220 : 72;
    data[offset + 2] = light ? 160 : 126;
    data[offset + 3] = 255;
  }
  const texture = device.createTexture({
    label: 'Attribute-aware per-instance LOD checker',
    size: [size, size, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  try {
    device.queue.writeTexture({ texture }, data, { bytesPerRow: size * 4 }, [size, size, 1]);
  } catch (error) {
    texture.destroy();
    throw error;
  }
  return texture;
}

export function createAttributeAwareInstanceLodGpuDemo(
  device: GPUDevice,
  context: GPUCanvasContext,
  canvas: HTMLCanvasElement,
  status: HTMLElement,
  nearControl: HTMLInputElement,
  farControl: HTMLInputElement,
): AttributeAwareInstanceLodGpuController {
  const scenario = verifyAttributeAwareInstanceLodScenario(canvas.height);
  const { source, prepared, radius, pixelTolerance } = scenario;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  const module = device.createShaderModule({ label: 'Attribute-aware instance LOD WGSL', code: SHADER });
  const pipeline = device.createRenderPipeline({
    label: 'Preuploaded attribute-aware per-instance LOD',
    layout: 'auto',
    vertex: {
      module,
      entryPoint: 'vs',
      buffers: [{
        arrayStride: 48,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x2' },
          { shaderLocation: 3, offset: 32, format: 'float32x4' },
        ],
      }],
    },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });

  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  const uploaded: UploadedLevel[] = [];
  let depth: GPUTexture | undefined;
  let disposed = false;
  try {
    for (let i = 0; i < source.levels.length; i += 1) {
      const level = source.levels[i]!;
      const vertexData = interleave(level);
      let vertex: GPUBuffer | undefined, index: GPUBuffer | undefined;
      try {
        vertex = device.createBuffer({
          label: 'Preuploaded attribute-aware LOD ' + i + ' vertex attributes',
          size: vertexData.byteLength,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        });
        buffers.push(vertex);
        index = device.createBuffer({
          label: 'Preuploaded attribute-aware LOD ' + i + ' indices',
          size: level.indices.byteLength,
          usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        });
        buffers.push(index);
        device.queue.writeBuffer(vertex, 0, vertexData);
        device.queue.writeBuffer(index, 0, level.indices);
        uploaded.push({
          vertex,
          index,
          indexCount: level.indices.length,
          ...createAttributeAwareUploadedLevelStatus(level),
        });
      } catch (error) {
        vertex?.destroy();
        index?.destroy();
        throw error;
      }
    }

    const texture = createChecker(device);
    textures.push(texture);
    const sampler = device.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'nearest', minFilter: 'nearest' });
    const makeInstance = (name: string, centerNdcX: number): InstanceState => {
      const uniform = device.createBuffer({
        label: name + ' instance selection/render uniforms',
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      buffers.push(uniform);
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniform } },
          { binding: 1, resource: texture.createView() },
          { binding: 2, resource: sampler },
        ],
      });
      return { name, selector: new PerInstancePositionLodSelector(), uniform, values: new Float32Array(8), bindGroup, selected: undefined };
    };
    const nearInstance = makeInstance('Near', -0.43);
    const farInstance = makeInstance('Far', 0.43);
    depth = device.createTexture({
      label: 'Attribute-aware instance LOD depth buffer',
      size: [canvas.width, canvas.height, 1],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    const updateDistances = (nearDistance: number, farDistance: number): void => {
      if (disposed) return;
      if (!Number.isFinite(nearDistance) || nearDistance <= 0 ||
          !Number.isFinite(farDistance) || farDistance <= 0) {
        throw new Error('camera distances must be finite and positive');
      }
      const aspect = canvas.width / Math.max(1, canvas.height);
      const focal = 1 / Math.tan(Math.PI / 6);
      const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: canvas.height, nearPlane: 0.1 };
      const choose = (instance: InstanceState, distance: number, centerNdc: number): SelectedPositionLod => {
        const modelX = centerNdc * distance * aspect / focal;
        const selected = instance.selector.select(
          prepared,
          { center: [0, 0, 0], radius },
          modelView(distance, modelX),
          camera,
          { pixelTolerance },
        );
        instance.selected = selected;
        instance.values.set([distance, modelX, aspect, focal, 1000, 0.1, 0, 0]);
        device.queue.writeBuffer(instance.uniform, 0, instance.values);
        return selected;
      };
      const near = choose(nearInstance, nearDistance, -0.43);
      const far = choose(farInstance, farDistance, 0.43);
      const encoder = device.createCommandEncoder({ label: 'Attribute-aware per-instance LOD frame' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0.055, g: 0.075, b: 0.1, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
        depthStencilAttachment: {
          view: depth!.createView(),
          depthClearValue: 1,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      pass.setPipeline(pipeline);
      for (const instance of [nearInstance, farInstance]) {
        const selected = instance.selected!;
        const level = uploaded[selected.selection.levelIndex];
        if (!level) throw new Error(instance.name + ' selected an unuploaded LOD level');
        pass.setBindGroup(0, instance.bindGroup);
        pass.setVertexBuffer(0, level.vertex);
        pass.setIndexBuffer(level.index, 'uint32');
        pass.drawIndexed(level.indexCount);
      }
      pass.end();
      device.queue.submit([encoder.finish()]);
      const formatReport = (name: string, result: SelectedPositionLod): string => {
        const level = uploaded[result.selection.levelIndex];
        if (!level) throw new Error(name + ' selected an unuploaded LOD level');
        return formatAttributeAwareUploadedLevelStatus(
          name,
          result.selection.levelIndex,
          level,
          result.selection.screenSpaceErrorBound,
          result.selection.nearPlaneUnbounded,
        );
      }
      status.dataset.state = 'pass';
      status.textContent = [
        'PASS: preuploaded levels drawn per instance',
        formatReport('Near instance', near),
        formatReport('Far instance', far),
        'Source triangles: ' + scenario.source.sourceTriangleCount,
        'Prepared levels: ' + uploaded.map((level) => level.triangleCount + ' tris / error ' + level.errorBound.toPrecision(5)).join(' | '),
        'Pixel tolerance: ' + pixelTolerance.toPrecision(4),
        'All levels uploaded once; distance updates only select existing indexed buffers.',
        'Near-plane scenario check: ' + scenario.nearPlaneSelection.selection.nearPlaneUnbounded + ', source level ' + scenario.nearPlaneSelection.selection.levelIndex,
      ].join('\\n');
    };

    updateDistances(Number(nearControl.value), Number(farControl.value));
    return {
      updateDistances,
      dispose(): void {
        if (disposed) return;
        disposed = true;
        for (const buffer of buffers) buffer.destroy();
        for (const texture of textures) texture.destroy();
        depth?.destroy();
      },
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    for (const texture of textures) texture.destroy();
    depth?.destroy();
    throw error;
  }
}
