import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { InstanceLodHysteresisSelector } from '../src/terra/geometry/instance-lod-hysteresis.ts';

const STRIDE = 64;
const POSITION_OFFSET = 0;
const COLOR_OFFSET = 48;

function writeTyped(device: GPUDevice, buffer: GPUBuffer, source: Float32Array | Uint32Array): void {
  const copy = new Uint8Array(new ArrayBuffer(source.byteLength));
  copy.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  device.queue.writeBuffer(buffer, 0, copy.buffer as ArrayBuffer);
}

function radiusOf(positions: Float32Array): number {
  let radius = 0;
  for (let i = 0; i < positions.length; i += 3) {
    radius = Math.max(radius, Math.hypot(positions[i]!, positions[i + 1]!, positions[i + 2]!));
  }
  if (!Number.isFinite(radius) || radius <= 0) throw new Error('source GLB mesh has invalid bounds');
  return radius;
}

function distanceMatrix(node: { localMatrix: Float32Array; setLocalMatrix(value: ArrayLike<number>): unknown; getWorldMatrix(): Float32Array }, distance: number): Float32Array {
  const matrix = node.localMatrix;
  matrix[14] = -distance;
  node.setLocalMatrix(matrix);
  return node.getWorldMatrix();
}

export async function runInstanceLodHysteresisGpuDemo(
  device: GPUDevice,
  context: GPUCanvasContext,
  canvas: HTMLCanvasElement,
  result: HTMLElement,
  cards: readonly HTMLElement[],
): Promise<void> {
  const buffers: GPUBuffer[] = [];
  try {
    const imported = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
    if (imported.primitives.length !== 1 || imported.scene.meshInstances.length !== 2) {
      throw new Error('self-authored GLB did not import its shared mesh and two instances');
    }
    const primitive = imported.primitives[0]!;
    const source = prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(primitive), {
      targetTriangleCounts: [180, 120, 60],
    });
    if (source.status !== 'prepared' || source.levels.length < 2) {
      throw new Error('self-authored GLB did not produce reduced attribute-aware levels');
    }
    const selectorSet = adaptAttributeAwareLodSet(source);
    const uploaded = repackAttributeAwareLodSetForViewer(source);
    const meshNode = imported.scene.meshInstances[0]!.node;
    const radius = radiusOf(primitive.positions);
    const selector = new InstanceLodHysteresisSelector();
    const sceneIdentity = {};
    const cameraIdentity = {};
    const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: canvas.height, nearPlane: 0.1 };
    const contextKey = {
      sceneIdentity,
      cameraIdentity,
      cameraDiscontinuityGeneration: 0,
      viewportWidth: canvas.width,
      viewportHeight: canvas.height,
    };
    const steps = [
      { label: 'Near cutoff · fresh', distance: 66 },
      { label: 'Move away · coarsen safely', distance: 72 },
      { label: 'Jitter back · retain coarse', distance: 66 },
      { label: 'Cross hard limit · refine', distance: 65 },
    ];
    const selected = steps.map((step) => {
      const resultForStep = selector.select(
        selectorSet,
        { center: [0, 0, 0], radius },
        distanceMatrix(meshNode, step.distance),
        camera,
        contextKey,
        { pixelTolerance: 80, hysteresisPixels: 8 },
      );
      if (resultForStep.selection.screenSpaceErrorBound > 80) {
        throw new Error('selector exceeded the 80px hard error bound');
      }
      return { ...step, result: resultForStep };
    });
    const cameraCut = selector.select(
      selectorSet,
      { center: [0, 0, 0], radius },
      distanceMatrix(meshNode, 66),
      camera,
      { ...contextKey, cameraDiscontinuityGeneration: 1 },
      { pixelTolerance: 80, hysteresisPixels: 8 },
    );
    const cameraCutIndex = cameraCut.selection.levelIndex;
    const expectedLevels = [1, 3, 3, 1];
    if (selected.some((entry, index) => entry.result.selection.levelIndex !== expectedLevels[index])) {
      throw new Error('GLB hysteresis sequence changed: ' +
        selected.map((entry) => entry.result.selection.levelIndex).join(','));
    }
    if (cameraCutIndex !== 1 || cameraCut.resetReason !== 'camera') {
      throw new Error('camera reset did not return to the finer level at the jitter boundary');
    }

    const module = device.createShaderModule({
      label: 'GLB LOD hysteresis visual shader',
      code: `struct Panel { offsetScale: vec4f };
@group(0) @binding(0) var<uniform> panel: Panel;
struct Out { @builtin(position) position: vec4f, @location(0) color: vec4f };
@vertex fn vs(@location(0) position: vec3f, @location(4) color: vec4f) -> Out {
 var o: Out;
 o.position = vec4f(position.xy * panel.offsetScale.z + panel.offsetScale.xy, 0.5, 1.0);
 o.color = color;
 return o;
}
@fragment fn fs(i: Out) -> @location(0) vec4f { return i.color; }`,
    });
    const pipeline = device.createRenderPipeline({
      label: 'GLB attribute-aware LOD visualizer',
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vs',
        buffers: [{
          arrayStride: STRIDE,
          attributes: [
            { shaderLocation: 0, offset: POSITION_OFFSET, format: 'float32x3' },
            { shaderLocation: 4, offset: COLOR_OFFSET, format: 'float32x4' },
          ],
        }],
      },
      fragment: { module, entryPoint: 'fs', targets: [{ format: navigator.gpu.getPreferredCanvasFormat() }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const bindLayout = pipeline.getBindGroupLayout(0);
    const drawBuffers: { vertex: GPUBuffer; index: GPUBuffer; count: number; group: GPUBindGroup }[] = [];
    const locations = [
      [-0.5, 0.5], [0.5, 0.5], [-0.5, -0.5], [0.5, -0.5],
    ] as const;
    for (let panelIndex = 0; panelIndex < selected.length; panelIndex += 1) {
      const levelIndex = selected[panelIndex]!.result.selection.levelIndex;
      const level = uploaded[levelIndex]!;
      const vertex = device.createBuffer({
        label: 'preuploaded LOD level ' + levelIndex + ' panel ' + panelIndex,
        size: level.vertices.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      const index = device.createBuffer({
        label: 'preuploaded LOD indices ' + levelIndex + ' panel ' + panelIndex,
        size: level.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      const uniformValues = new Float32Array([
        locations[panelIndex]![0],
        locations[panelIndex]![1],
        0.065,
        0,
      ]);
      const uniform = device.createBuffer({
        label: 'LOD panel offset ' + panelIndex,
        size: uniformValues.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      buffers.push(vertex, index, uniform);
      writeTyped(device, vertex, level.vertices);
      writeTyped(device, index, level.indices);
      writeTyped(device, uniform, uniformValues);
      const group = device.createBindGroup({
        layout: bindLayout,
        entries: [{ binding: 0, resource: { buffer: uniform } }],
      });
      drawBuffers.push({ vertex, index, count: level.indexCount, group });
      const status = cards[panelIndex]!;
      status.textContent = stepStatus(selected[panelIndex]!);
    }

    context.configure({
      device,
      format: navigator.gpu.getPreferredCanvasFormat(),
      alphaMode: 'opaque',
    });
    const encoder = device.createCommandEncoder({ label: 'draw four selected GLB LOD levels' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.045, g: 0.065, b: 0.09, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    for (const draw of drawBuffers) {
      pass.setBindGroup(0, draw.group);
      pass.setVertexBuffer(0, draw.vertex);
      pass.setIndexBuffer(draw.index, 'uint32');
      pass.drawIndexed(draw.count);
    }
    pass.end();
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();

    result.dataset.state = 'rendered';
    result.textContent = [
      'RENDERED: each panel draws its actual preuploaded indexed level from the imported GLB.',
      'Camera sequence levels: ' + selected.map((entry) => entry.result.selection.levelIndex).join(' → ') +
        '; triangles: ' + selected.map((entry) => entry.result.selection.triangleCount).join(' → ') + '.',
      'A new camera generation at distance 66 resets to level ' + cameraCutIndex + '.',
      'This page verifies submitted GPU drawing and CPU selector labels; it does not read back pixels or measure performance.',
    ].join('\n');
  } catch (error) {
    result.dataset.state = 'fail';
    result.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    throw error;
  } finally {
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* device cleanup */ }
    }
  }
}

function stepStatus(step: {
  readonly label: string;
  readonly distance: number;
  readonly result: {
    readonly selection: {
      readonly levelIndex: number;
      readonly triangleCount: number;
      readonly screenSpaceErrorBound: number;
    };
    readonly resetReason: string | null;
  };
}): string {
  return step.label + '\n' +
    'camera distance: ' + step.distance + '\n' +
    'selected level: ' + step.result.selection.levelIndex +
    ' · triangles: ' + step.result.selection.triangleCount +
    ' · conservative bound: ' + step.result.selection.screenSpaceErrorBound.toFixed(2) + ' px' +
    (step.result.resetReason ? ' · reset: ' + step.result.resetReason : '');
}
