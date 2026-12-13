import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { ViewerAttributeAwareLodWorkerClient } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-worker.ts';
import { repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';

export type TerraWorkerFixtureProgress = (phase: string) => void;

function bytes(view: ArrayBufferView): Uint8Array {
  return new Uint8Array(view.buffer, view.byteOffset, view.byteLength).slice();
}

function equalBytes(actual: ArrayBufferView, expected: ArrayBufferView, label: string): void {
  const actualBytes = bytes(actual), expectedBytes = bytes(expected);
  if (actualBytes.length !== expectedBytes.length) {
    throw new Error(label + ' byte length differs: ' + actualBytes.length + ' vs ' + expectedBytes.length);
  }
  for (let index = 0; index < actualBytes.length; index += 1) {
    if (actualBytes[index] !== expectedBytes[index]) {
      throw new Error(label + ' differs at byte ' + index + ': ' + actualBytes[index] + ' vs ' + expectedBytes[index]);
    }
  }
}

function copyViews<T extends Record<string, ArrayBufferView>>(views: T): { [K in keyof T]: Uint8Array } {
  return Object.fromEntries(
    Object.entries(views).map(([name, view]) => [name, bytes(view)]),
  ) as { [K in keyof T]: Uint8Array };
}

function assertViewMapEqual(
  actual: Readonly<Record<string, ArrayBufferView>>,
  expected: Readonly<Record<string, Uint8Array>>,
  label: string,
): void {
  const names = Object.keys(expected).sort();
  if (JSON.stringify(Object.keys(actual).sort()) !== JSON.stringify(names)) {
    throw new Error(label + ' semantic set differs');
  }
  for (const name of names) equalBytes(actual[name]!, expected[name]!, label + ' ' + name);
}

function arrayByteSize(views: readonly ArrayBufferView[]): number {
  return views.reduce((sum, view) => sum + view.byteLength, 0);
}

export async function runTerraGltfAttributeAwareLodWorkerFixture(
  report: TerraWorkerFixtureProgress = () => {},
): Promise<string> {
  if (typeof Worker === 'undefined') throw new Error('This fixture requires browser module Worker support.');

  report('Building and importing the production GLB fixture…');
  const loaded = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  if (loaded.animations.length !== 0 || loaded.primitives.length !== 1 || loaded.scene.meshInstances.length !== 2) {
    throw new Error('Fixture GLB did not import as one shared primitive with two static instances.');
  }
  const primitive = loaded.primitives[0]!;
  const sourceBefore = {
    positions: bytes(primitive.positions),
    indices: bytes(primitive.indices),
    attributes: copyViews(primitive.attributes as unknown as Record<string, ArrayBufferView>),
  };

  report('Adapting imported attributes and preparing the synchronous CPU oracle…');
  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  const inputBefore = {
    positions: bytes(input.positions),
    indices: bytes(input.indices),
    attributes: copyViews(input.attributes),
  };
  const targetTriangleCounts = [180, 120, 60];
  const expectedPrepared = prepareAttributeAwareLods(input, { targetTriangleCounts });
  const expectedRepacked = repackAttributeAwareLodSetForViewer(expectedPrepared);

  report('Running the real Vite module Worker…');
  const client = new ViewerAttributeAwareLodWorkerClient();
  const abortController = new AbortController();
  const timeoutId = window.setTimeout(() => abortController.abort(), 30_000);
  let result: Awaited<ReturnType<typeof client.prepare>> | undefined;
  try {
    result = await client.prepare(input, { targetTriangleCounts }, abortController.signal);
    if (result.prepared.status !== expectedPrepared.status ||
        result.prepared.sourceTriangleCount !== expectedPrepared.sourceTriangleCount ||
        JSON.stringify(result.prepared.diagnostics) !== JSON.stringify(expectedPrepared.diagnostics)) {
      throw new Error('Worker preparation metadata differs from the synchronous CPU oracle.');
    }
    if (result.prepared.levels.length !== expectedPrepared.levels.length ||
        result.repacked.length !== expectedRepacked.length) {
      throw new Error('Worker returned a different number of prepared/repacked levels.');
    }

    let countedResultBytes = 0;
    for (let levelIndex = 0; levelIndex < expectedPrepared.levels.length; levelIndex += 1) {
      const actualLevel = result.prepared.levels[levelIndex]!;
      const expectedLevel = expectedPrepared.levels[levelIndex]!;
      if (actualLevel.kind !== expectedLevel.kind ||
          actualLevel.triangleCount !== expectedLevel.triangleCount ||
          actualLevel.objectSpaceErrorBound !== expectedLevel.objectSpaceErrorBound ||
          actualLevel.collapseCount !== expectedLevel.collapseCount) {
        throw new Error('Prepared L' + levelIndex + ' metadata differs from the CPU oracle.');
      }
      equalBytes(actualLevel.positions, expectedLevel.positions, 'prepared L' + levelIndex + ' POSITION');
      equalBytes(actualLevel.indices, expectedLevel.indices, 'prepared L' + levelIndex + ' indices');
      assertViewMapEqual(
        actualLevel.attributes as unknown as Record<string, ArrayBufferView>,
        copyViews(expectedLevel.attributes as unknown as Record<string, ArrayBufferView>),
        'prepared L' + levelIndex + ' attributes',
      );
      countedResultBytes += arrayByteSize([
        actualLevel.positions,
        actualLevel.indices,
        ...Object.values(actualLevel.attributes),
      ]);

      const actualPacked = result.repacked[levelIndex]!;
      const expectedPacked = expectedRepacked[levelIndex]!;
      if (actualPacked.triangleCount !== expectedPacked.triangleCount ||
          actualPacked.objectSpaceErrorBound !== expectedPacked.objectSpaceErrorBound) {
        throw new Error('Viewer-layout L' + levelIndex + ' metadata differs from the CPU oracle.');
      }
      equalBytes(actualPacked.vertices, expectedPacked.vertices, 'viewer L' + levelIndex + ' vertex data');
      equalBytes(actualPacked.indices, expectedPacked.indices, 'viewer L' + levelIndex + ' indices');
      countedResultBytes += arrayByteSize([actualPacked.vertices, actualPacked.indices]);
    }
    if (countedResultBytes !== result.byteSize) {
      throw new Error('Worker lease byteSize mismatch: reported ' + result.byteSize + ', counted ' + countedResultBytes);
    }
    if (client.retainedBytes !== result.byteSize || client.reservedBytes !== 0) {
      throw new Error('Worker result lease accounting is inconsistent before release.');
    }

    equalBytes(primitive.positions, sourceBefore.positions, 'imported source POSITION immutability');
    equalBytes(primitive.indices, sourceBefore.indices, 'imported source index immutability');
    assertViewMapEqual(
      primitive.attributes as unknown as Record<string, ArrayBufferView>,
      sourceBefore.attributes,
      'imported source attributes immutability',
    );
    equalBytes(input.positions, inputBefore.positions, 'adapted POSITION immutability');
    equalBytes(input.indices, inputBefore.indices, 'adapted index immutability');
    assertViewMapEqual(input.attributes, inputBefore.attributes, 'adapted attribute immutability');

    const summary = result.prepared.levels.map((level) => level.triangleCount).join('/');
    result.release();
    if (client.retainedBytes !== 0) throw new Error('Worker lease did not release retained-byte accounting.');
    return 'PASS: actual module Worker matched CPU prepared + repacked bytes for levels ' + summary +
      '; imported and adapted source arrays stayed unchanged; lease released (' + countedResultBytes + ' B).';
  } finally {
    window.clearTimeout(timeoutId);
    result?.release();
    client.dispose();
  }
}
