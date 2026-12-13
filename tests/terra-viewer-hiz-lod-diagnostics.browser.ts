import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { createViewerHiZIndirectDrawFilter } from '../src/terra/viewer/geometry/viewer-hiz-indirect.ts';
import { createViewerHiZGpuDiagnostics } from '../src/terra/viewer/geometry/viewer-hiz-gpu-diagnostics.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';

const output = document.querySelector<HTMLElement>('#result');
if (!output) throw new Error('Missing #result');

function check(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function upload(device: GPUDevice, buffer: GPUBuffer, source: ArrayBufferView): void {
  const bytes = new Uint8Array(new ArrayBuffer(source.byteLength));
  bytes.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  device.queue.writeBuffer(buffer, 0, bytes.buffer as ArrayBuffer);
}

function radiusOf(positions: Float32Array): number {
  let radius = 0;
  for (let index = 0; index < positions.length; index += 3) {
    radius = Math.max(radius, Math.hypot(positions[index]!, positions[index + 1]!, positions[index + 2]!));
  }
  return radius;
}

async function run(): Promise<void> {
  check(!!navigator.gpu, 'WebGPU is unavailable');
  output!.textContent = 'Importing GLB and preparing selected LODs…';
  const adapter = await navigator.gpu.requestAdapter();
  check(adapter !== null, 'No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  let filter: Awaited<ReturnType<typeof createViewerHiZIndirectDrawFilter>> | undefined;
  let diagnostics: Awaited<ReturnType<typeof createViewerHiZGpuDiagnostics>> | undefined;
  try {
    const imported = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
    check(imported.primitives.length === 1 && imported.scene.meshInstances.length === 2,
      'Expected one shared GLB primitive referenced by two instances');
    const primitive = imported.primitives[0]!;
    const prepared = prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(primitive), {
      targetTriangleCounts: [180, 120, 60],
    });
    check(prepared.status === 'prepared' && prepared.levels.length >= 2,
      'Imported GLB did not produce at least one reduced LOD');
    const positionSet = adaptAttributeAwareLodSet(prepared);
    const radius = radiusOf(primitive.positions);
    const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: 720, nearPlane: 0.1 };
    const toleranceCandidates: number[] = [];
    for (let tolerance = 1; tolerance <= 2048; tolerance *= 1.35) toleranceCandidates.push(tolerance);
    let chosen: Array<{ levelIndex: number; indexCount: number }> | undefined;
    let chosenTolerance = 0;
    for (const tolerance of toleranceCandidates) {
      const selections = imported.scene.meshInstances.map(instance => {
        const selection = new PerInstancePositionLodSelector().select(
          positionSet,
          { center: [0, 0, 0], radius },
          instance.node.worldMatrix,
          camera,
          { pixelTolerance: tolerance },
        ).selection;
        return { levelIndex: selection.levelIndex, indexCount: prepared.levels[selection.levelIndex]!.indices.length };
      });
      if (selections[0]!.levelIndex < selections[1]!.levelIndex && selections[1]!.levelIndex > 0) {
        chosen = selections;
        chosenTolerance = tolerance;
        break;
      }
    }
    check(chosen !== undefined, 'Near/far GLB instances did not select different LOD levels');
    const lodIndices = new Uint8Array(chosen.map(value => value.levelIndex));
    const visibleFlags = new Uint32Array([0, 1]); // GPU filter contract: 0 visible, 1 occluded.
    const visibilityBuffer = device.createBuffer({
      label: 'Hi-Z LOD diagnostic visibility fixture',
      size: visibleFlags.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    buffers.push(visibilityBuffer);
    upload(device, visibilityBuffer, visibleFlags);
    filter = await createViewerHiZIndirectDrawFilter(device, visibilityBuffer, [
      { indexCount: chosen[0]!.indexCount, firstIndex: 0 },
      { indexCount: chosen[1]!.indexCount, firstIndex: 0 },
    ]);
    diagnostics = await createViewerHiZGpuDiagnostics(device, {
      clusterCount: 2,
      maxReadbackSlots: 1,
      maxTotalReadbackBytes: 1024,
    });

    const encoder = device.createCommandEncoder({ label: 'LOD-aware asynchronous indirect diagnostics' });
    filter.encode(encoder);
    const ticket = diagnostics.encode(encoder, filter.commandsBuffer, lodIndices);
    check(ticket !== undefined, 'Diagnostic readback ring unexpectedly dropped the first capture');
    const dropped = diagnostics.encode(encoder, filter.commandsBuffer, lodIndices);
    check(dropped === undefined && diagnostics.droppedCaptureCount === 1,
      'busy diagnostic ring must report a dropped capture without blocking');
    device.queue.submit([encoder.finish()]);
    const sample = await ticket.collectAfterSubmission(device.queue.onSubmittedWorkDone());
    check(sample.visibleClusterCount === 1 && sample.culledClusterCount === 1,
      'GPU indirect records did not report one visible and one culled command');
    check(sample.submittedTriangleCount === chosen[0]!.indexCount / 3,
      'Submitted triangle count did not use the selected visible LOD indexCount');
    check(sample.lodLevels?.length === 2, 'Expected a per-selected-LOD breakdown');
    const expectedByLevel = [...chosen]
      .sort((a, b) => a.levelIndex - b.levelIndex)
      .map((selection) => {
        const sameLevel = chosen!.filter(item => item.levelIndex === selection.levelIndex);
        const expectedVisible = chosen!.findIndex(item => item.levelIndex === selection.levelIndex) === 0 ? 1 : 0;
        return {
          levelIndex: selection.levelIndex,
          commandCount: sameLevel.length,
          visibleCommandCount: expectedVisible,
          culledCommandCount: sameLevel.length - expectedVisible,
          submittedTriangleCount: expectedVisible * selection.indexCount / 3,
        };
      });
    check(JSON.stringify(sample.lodLevels) === JSON.stringify(expectedByLevel),
      'Per-LOD readback totals differ from current selected indices: ' + JSON.stringify(sample.lodLevels));

    output!.dataset.state = 'pass';
    output!.textContent = [
      'PASS: imported GLB → per-instance LOD selection → GPU indirect filter → async readback of submitted arguments.',
      'Tolerance: ' + chosenTolerance.toFixed(2) + ' px; selected levels: ' +
        chosen.map(item => item.levelIndex).join('/') + '; selected triangles: ' +
        chosen.map(item => item.indexCount / 3).join('/'),
      'Indirect args: visible 1, culled 1, submitted triangles ' + sample.submittedTriangleCount + '.',
      'By selected LOD: ' + sample.lodLevels!.map(level =>
        'L' + level.levelIndex + ' ' + level.submittedTriangleCount + ' triangles (' +
        level.visibleCommandCount + '/' + level.commandCount + ' visible)',
      ).join('; ') + '.',
      'Readback is asynchronous after queue submission; no frame waits for mapping in the production API. A second capture was dropped while the one-slot ring was busy: ' + diagnostics.droppedCaptureCount + '.',
      'Limits: fixture visibility flags are supplied to the GPU filter; this page tests GPU-produced indirect args and LOD accounting, not the depth pyramid/predicate, viewer integration, pixels, or performance.',
    ].join('\\n');
  } finally {
    diagnostics?.dispose();
    filter?.dispose();
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* continue cleanup */ }
    }
    device.destroy();
  }
}

void run().catch(error => {
  output!.dataset.state = 'fail';
  output!.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error));
});
