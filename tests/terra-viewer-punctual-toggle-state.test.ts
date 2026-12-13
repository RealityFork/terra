import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveViewerPunctualToggleUiState } from '../src/terra/viewer/lighting/viewer-punctual-toggle-state.ts';

test('async punctual candidate completion cannot re-enable imported PBR for an unlit scene', async () => {
  const candidateResult = await Promise.resolve({
    rendererError: undefined,
    controllerReason: undefined,
  });
  const state = resolveViewerPunctualToggleUiState({
    sceneHasUnlitMaterials: true,
    ...candidateResult,
  });

  assert.equal(state.checked, false);
  assert.equal(state.disabled, true);
  assert.match(state.status, /^Unavailable · .*KHR_materials_unlit/);
});

test('PBR-only scene exposes ready or candidate fallback state after commit', () => {
  assert.deepEqual(resolveViewerPunctualToggleUiState({
    sceneHasUnlitMaterials: false,
  }), {
    checked: false,
    disabled: false,
    status: 'Ready · imported punctual lights are disabled by default.',
  });

  assert.deepEqual(resolveViewerPunctualToggleUiState({
    sceneHasUnlitMaterials: false,
    controllerReason: 'SSAO is active',
  }), {
    checked: false,
    disabled: false,
    status: 'Fallback · SSAO is active',
  });
});

test('unlit explanation takes priority over candidate diagnostics', () => {
  const state = resolveViewerPunctualToggleUiState({
    sceneHasUnlitMaterials: true,
    rendererError: 'pipeline validation failed',
  });
  assert.equal(state.disabled, true);
  assert.match(state.status, /KHR_materials_unlit/);
  assert.doesNotMatch(state.status, /pipeline validation failed/);
});

test('malformed toggle candidate state is rejected', () => {
  assert.throws(() => resolveViewerPunctualToggleUiState({
    sceneHasUnlitMaterials: 'true',
  } as unknown as Parameters<typeof resolveViewerPunctualToggleUiState>[0]), /malformed/);
});
