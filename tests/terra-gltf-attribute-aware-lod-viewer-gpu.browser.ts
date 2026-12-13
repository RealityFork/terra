import { mat4 } from '../src/math.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { assessViewerAttributeAwareLodEligibility } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-eligibility.ts';
import {
  repackAttributeAwareLodSetForViewer,
  VIEWER_LOD_VERTEX_ATTRIBUTE_LAYOUT,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';

const VIEWER_LAYOUT_SHADER = `
struct Transform { mvp: mat4x4<f32> }
@group(0) @binding(0) var<uniform> transform: Transform;

struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) color: vec4<f32>,
}

@vertex
fn vertexMain(
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) tangent: vec4<f32>,
  @location(4) color: vec4<f32>,
) -> VertexOut {
  var output: VertexOut;
  output.position = transform.mvp * vec4<f32>(position, 1.0);
  output.normal = normal;
  output.uv = uv;
  output.color = color + tangent * 0.0;
  return output;
}

@fragment
fn fragmentMain(input: VertexOut) -> @location(0) vec4<f32> {
  let lightDirection = normalize(vec3<f32>(-0.3, 0.4, 1.0));
  let diffuse = 0.25 + 0.75 * max(dot(normalize(input.normal), lightDirection), 0.0);
  let uvPattern = 0.92 + 0.08 * abs(sin(input.uv.x * 20.0) * cos(input.uv.y * 20.0));
  return vec4<f32>(input.color.rgb * diffuse * uvPattern, 1.0);
}
`;

interface UploadedLevel {
  readonly vertexBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  readonly indexCount: number;
  readonly triangleCount: number;
}
interface InstanceDraw {
  readonly label: string;
  readonly z: number;
  readonly levelIndex: number;
  readonly triangleCount: number;
  readonly uniformBuffer: GPUBuffer;
  readonly bindGroup: GPUBindGroup;
}

function fail(message: string): never { throw new Error(message); }

function sphereRadius(positions: Float32Array): number {
  let radius = 0;
  for (let offset = 0; offset < positions.length; offset += 3) {
    radius = Math.max(radius, Math.hypot(
      positions[offset]!, positions[offset + 1]!, positions[offset + 2]!,
    ));
  }
  if (!(radius > 0) || !Number.isFinite(radius)) fail('Imported POSITION has no finite nonzero local sphere.');
  return radius;
}

function selectLevelIndex(
  selectorSet: ReturnType<typeof adaptAttributeAwareLodSet>,
  worldMatrix: Float32Array,
  radius: number,
  pixelTolerance: number,
): number {
  return new PerInstancePositionLodSelector().select(
    selectorSet,
    { center: [0, 0, 0], radius },
    worldMatrix,
    {
      verticalFovRadians: Math.PI / 3,
      viewportHeightPixels: 480,
      nearPlane: 0.1,
    },
    { pixelTolerance },
  ).selection.levelIndex;
}

function findPixelTolerance(
  selectorSet: ReturnType<typeof adaptAttributeAwareLodSet>,
  nearMatrix: Float32Array,
  farMatrix: Float32Array,
  radius: number,
): { pixelTolerance: number; nearLevelIndex: number; farLevelIndex: number } {
  for (let pixelTolerance = 0.1; pixelTolerance <= 1000; pixelTolerance *= 1.5) {
    const nearLevelIndex = selectLevelIndex(selectorSet, nearMatrix, radius, pixelTolerance);
    const farLevelIndex = selectLevelIndex(selectorSet, farMatrix, radius, pixelTolerance);
    if (nearLevelIndex < farLevelIndex) return { pixelTolerance, nearLevelIndex, farLevelIndex };
  }
  return fail('No pixel tolerance made the imported near/far instances select different levels.');
}

/**
 * Run the imported GLB → LOD → exact viewer-layout repack → WebGPU indexed draw fixture.
 * The render pipeline uses the viewer's fixed 64-byte input layout, with a compact
 * standalone shader so this fixture has no dependency on the live viewer module.
 */
export async function runImportedGlbViewerLodGpuFixture(
  device: GPUDevice,
  context: GPUCanvasContext,
  canvas: HTMLCanvasElement,
  result: HTMLElement,
): Promise<() => void> {
  const parsed = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  if (parsed.animations.length !== 0 || parsed.primitives.length !== 1 ||
      parsed.scene.meshInstances.length !== 2) {
    fail('Fixture GLB did not import as one static shared primitive and two instances.');
  }
  const primitive = parsed.primitives[0]!;
  const nearInstance = parsed.scene.meshInstances[0]!;
  const farInstance = parsed.scene.meshInstances[1]!;
  const nearZ = nearInstance.node.worldMatrix[14]!;
  const farZ = farInstance.node.worldMatrix[14]!;
  if (!(nearZ > farZ && nearZ < 0 && farZ < 0)) fail('Expected near and far imported nodes at negative Z.');

  const sourcePositionSnapshot = primitive.positions.slice();
  const sourceIndexSnapshot = primitive.indices.slice();
  const sourceAttributeSnapshots = Object.fromEntries(
    Object.entries(primitive.attributes).map(([semantic, attribute]) => [semantic, attribute.values.slice()]),
  );
  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  const candidateTargets = [180, 120, 60];
  const eligibility = assessViewerAttributeAwareLodEligibility({
    primitive,
    material: null,
    isStatic: true,
    hasAnimation: false,
    hasSkin: false,
    morphTargetCount: 0,
    sourceAttributesAreStable: true,
    requestedTargets: candidateTargets.filter((target) => target < input.indices.length / 3),
    instanceCount: parsed.scene.meshInstances.length,
  });
  if (!eligibility.eligible) fail('Imported primitive is ineligible: ' + eligibility.reasons.join(', '));

  const prepared = prepareAttributeAwareLods(input, {
    targetTriangleCounts: candidateTargets.filter((target) => target < input.indices.length / 3),
  });
  const repacked = repackAttributeAwareLodSetForViewer(prepared);
  if (repacked.length < 2) fail('LOD preparation produced no reduced level.');
  const selectorSet = adaptAttributeAwareLodSet(prepared);
  const localRadius = sphereRadius(primitive.positions);
  const selected = findPixelTolerance(
    selectorSet, nearInstance.node.worldMatrix, farInstance.node.worldMatrix, localRadius,
  );
  const nearLevel = repacked[selected.nearLevelIndex]!;
  const farLevel = repacked[selected.farLevelIndex]!;
  if (!(nearLevel.triangleCount > farLevel.triangleCount)) {
    fail('Near instance did not retain more triangles than the far instance.');
  }
  if (!nearLevel.vertices.length || !nearLevel.indices.length || !farLevel.vertices.length || !farLevel.indices.length) {
    fail('Selected repacked levels have empty viewer vertex/index data.');
  }
  if (!nearLevel.vertices.every(Number.isFinite) || !farLevel.vertices.every(Number.isFinite)) {
    fail('Selected repacked viewer vertices contain non-finite values.');
  }
  if (primitive.positions.some((value, index) => value !== sourcePositionSnapshot[index]) ||
      primitive.indices.some((value, index) => value !== sourceIndexSnapshot[index]) ||
      Object.entries(sourceAttributeSnapshots).some(([semantic, snapshot]) =>
        primitive.attributes[semantic]?.values.some((value, index) => value !== snapshot[index]) ?? true)) {
    fail('LOD preparation or repack mutated imported source geometry or attributes.');
  }

  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  const allocations: GPUBuffer[] = [];
  let disposed = false;
  try {
    const module = device.createShaderModule({ label: 'Imported GLB viewer-layout LOD fixture', code: VIEWER_LAYOUT_SHADER });
    const compilation = await module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length) {
      fail('Viewer-layout WGSL failed: ' + shaderErrors.map((message) => message.message).join('; '));
    }

    device.pushErrorScope('internal');
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');

    let pipeline: GPURenderPipeline | undefined;
    let allocationError: unknown;
    let uploadedLevels: UploadedLevel[] = [];
    let instanceDraws: InstanceDraw[] = [];
    const pending: GPUBuffer[] = [];
    try {
      pipeline = device.createRenderPipeline({
        label: 'Imported GLB fixed viewer vertex layout pipeline',
        layout: 'auto',
        vertex: {
          module,
          entryPoint: 'vertexMain',
          buffers: [{
            arrayStride: 64,
            attributes: VIEWER_LOD_VERTEX_ATTRIBUTE_LAYOUT.map((attribute) => ({
              shaderLocation: attribute.shaderLocation,
              offset: attribute.offset,
              format: attribute.format as GPUVertexFormat,
            })),
          }],
        },
        fragment: {
          module,
          entryPoint: 'fragmentMain',
          targets: [{ format }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
      for (let index = 0; index < repacked.length; index += 1) {
        const level = repacked[index]!;
        const vertexBuffer = device.createBuffer({
          label: 'Imported GLB LOD ' + index + ' viewer-layout vertices',
          size: level.vertices.byteLength,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        });
        pending.push(vertexBuffer);
        const indexBuffer = device.createBuffer({
          label: 'Imported GLB LOD ' + index + ' uint32 indices',
          size: level.indices.byteLength,
          usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        });
        pending.push(indexBuffer);
        device.queue.writeBuffer(vertexBuffer, 0, new Float32Array(level.vertices));
        device.queue.writeBuffer(indexBuffer, 0, new Uint32Array(level.indices));
        uploadedLevels.push({
          vertexBuffer,
          indexBuffer,
          indexCount: level.indexCount,
          triangleCount: level.triangleCount,
        });
      }

      const projection = mat4.perspectiveZO(mat4.create(), Math.PI / 3, (canvas.width / 2) / canvas.height, 0.1, 100);
      const bindGroupLayout = pipeline.getBindGroupLayout(0);
      for (const [label, instance, levelIndex] of [
        ['near', nearInstance, selected.nearLevelIndex],
        ['far', farInstance, selected.farLevelIndex],
      ] as const) {
        const mvp = mat4.multiply(mat4.create(), projection, instance.node.worldMatrix);
        const uniformBuffer = device.createBuffer({
          label: 'Imported GLB ' + label + ' model-view-projection',
          size: 64,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        pending.push(uniformBuffer);
        device.queue.writeBuffer(uniformBuffer, 0, new Float32Array(mvp));
        const bindGroup = device.createBindGroup({
          layout: bindGroupLayout,
          entries: [{ binding: 0, resource: { buffer: uniformBuffer } }],
        });
        instanceDraws.push({
          label,
          z: instance.node.worldMatrix[14]!,
          levelIndex,
          triangleCount: repacked[levelIndex]!.triangleCount,
          uniformBuffer,
          bindGroup,
        });
      }
    } catch (error) {
      allocationError = error;
    }

    const pendingPops: Promise<GPUError | null>[] = [];
    const popErrors: unknown[] = [];
    for (let count = 0; count < 3; count += 1) {
      try { pendingPops.push(device.popErrorScope()); } catch (error) { popErrors.push(error); }
    }
    const settled = await Promise.allSettled(pendingPops);
    for (const item of settled) {
      if (item.status === 'rejected') popErrors.push(item.reason);
      else if (item.value) popErrors.push(item.value);
    }
    if (allocationError || popErrors.length || !pipeline) {
      for (const buffer of pending) buffer.destroy();
      fail('Viewer-layout GPU setup failed: ' + (allocationError instanceof Error
        ? allocationError.message
        : popErrors.map((error) => error instanceof Error ? error.message : String(error)).join('; ') || 'pipeline unavailable'));
    }
    allocations.push(...pending);
    const renderPipeline = pipeline;

    device.pushErrorScope('validation');
    let drawError: unknown;
    try {
      const encoder = device.createCommandEncoder({ label: 'Imported GLB near/far LOD indexed draw' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0.035, g: 0.055, b: 0.075, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(renderPipeline);
      for (let index = 0; index < instanceDraws.length; index += 1) {
        const item = instanceDraws[index]!;
        const level = uploadedLevels[item.levelIndex]!;
        const viewportWidth = canvas.width / 2;
        pass.setViewport(index * viewportWidth, 0, viewportWidth, canvas.height, 0, 1);
        pass.setBindGroup(0, item.bindGroup);
        pass.setVertexBuffer(0, level.vertexBuffer);
        pass.setIndexBuffer(level.indexBuffer, 'uint32');
        pass.drawIndexed(level.indexCount);
      }
      pass.end();
      device.queue.submit([encoder.finish()]);
    } catch (error) {
      drawError = error;
    }
    let drawValidation: GPUError | null = null;
    try { drawValidation = await device.popErrorScope(); }
    catch (error) { drawError ??= error; }
    if (drawError || drawValidation) {
      fail('Viewer-layout indexed draw failed: ' + (drawError instanceof Error
        ? drawError.message
        : drawValidation?.message ?? String(drawError)));
    }

    result.dataset.state = 'pass';
    result.textContent = [
      'PASS: imported GLB → StaticPrimitive adapter → attribute-aware LOD → viewer repack → indexed GPU draws',
      'One shared imported mesh; two nodes selected different cached levels independently.',
      'Pixel tolerance: ' + selected.pixelTolerance.toPrecision(4) + ' px',
      'Near node z=' + nearZ.toFixed(1) + ': LOD ' + selected.nearLevelIndex + ', ' + nearLevel.triangleCount + ' triangles',
      'Far node z=' + farZ.toFixed(1) + ': LOD ' + selected.farLevelIndex + ', ' + farLevel.triangleCount + ' triangles',
      'Source: LOD 0, ' + repacked[0]!.triangleCount + ' triangles; prepared levels: ' + repacked.map((level) => level.triangleCount).join(' → '),
      'Vertex contract: stride 64 bytes; offsets 0/12/24/32/48; source-level repack compared against production viewer geometry in CPU regression.',
    ].join('\n');

    return () => {
      if (disposed) return;
      disposed = true;
      for (const buffer of allocations) buffer.destroy();
      context.unconfigure();
    };
  } catch (error) {
    for (const buffer of allocations) {
      try { buffer.destroy(); } catch { /* Keep cleanup best effort. */ }
    }
    try { context.unconfigure(); } catch { /* Context may not have configured. */ }
    throw error;
  }
}
