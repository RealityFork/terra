import assert from 'node:assert/strict';
import test from 'node:test';
import { selectViewerPunctualFrame, viewerPunctualModes, type ViewerPunctualModeInput } from '../src/terra/viewer/lighting/viewer-punctual-frame-selection.ts';
import type { ViewerPreparedDrawItem } from '../src/terra/viewer/viewer-scene-draw-stage.ts';
import type { TerraPunctualLightViewerIntegration } from '../src/terra/gltf/lighting/gltf-punctual-light-viewer-integration.ts';

const draw = (visible: boolean, mirrored: boolean, lod?: unknown) =>
  ({ instance: { visible, mirrored }, attributeAwareLod: lod }) as ViewerPreparedDrawItem & { attributeAwareLod?: unknown };
const modes: ViewerPunctualModeInput<ViewerPreparedDrawItem> = {
  drawItems: [draw(true, false), draw(false, true)], requested: true, unlitMaterialPresent: false,
  directionalShadowActive: false, cascadedShadowActive: false, ssaoActive: false, clusterActive: false,
  workgroupCompactActive: false, skinningActive: false, morphActive: false, rendererMirrored: false,
  hizActive: false, specularIblActive: false, lodRequested: false,
};
test('shadow gate requires current direct frame and only visible instances determine winding', () => {
  assert.equal(viewerPunctualModes(modes).mirrorWindingCompatible, true);
  assert.equal(viewerPunctualModes(modes, undefined, true).directPbrEnabled, false);
  const withLod = { ...modes, drawItems: [draw(true, true, {})] };
  assert.equal(viewerPunctualModes(withLod).mirrorWindingCompatible, false);
  assert.equal(viewerPunctualModes(withLod).attributeAwareLodActive, true);
});
test('selection snapshots current node matrices and preserves unavailable status policy', () => {
  let captured: any;
  const integration = { selectFrame(value: unknown) { captured = value; return {
    lightingMode: 'punctual-direct', controllerFrame: { lights: { lightCount: 2 } },
  }; } } as unknown as TerraPunctualLightViewerIntegration;
  const matrices = [new Float32Array(16), new Float32Array(16)];
  const result = selectViewerPunctualFrame({ modes, integration, nodeCount: 2, getNodeWorldMatrix: index => matrices[index],
    sceneUniformBuffer: {} as GPUBuffer, diffuseShUniformBuffer: {} as GPUBuffer,
    sceneBindGroup: {} as GPUBindGroup, opaquePipeline: {} as GPURenderPipeline });
  assert.equal(result.frame?.lightingMode, 'punctual-direct');
  assert.match(result.status!, /2 imported lights/);
  assert.equal(captured.worldMatrices[1], matrices[1]);
  assert.match(selectViewerPunctualFrame({ modes, nodeCount: 0, getNodeWorldMatrix: () => undefined }).status!, /unavailable/);
  assert.equal(selectViewerPunctualFrame({ modes: { ...modes, requested: false }, nodeCount: 0, getNodeWorldMatrix: () => undefined }).status, undefined);
});
