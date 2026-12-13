import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { composeTerraViewerIorClearcoatShader } from '../src/terra/viewer/materials/viewer-ior-clearcoat-pbr.ts';
import { composeTerraViewerIorSpecularShader } from '../src/terra/viewer/materials/viewer-ior-specular-pbr.ts';
import { composeTerraViewerIorSpecularClearcoatShader } from '../src/terra/viewer/materials/viewer-ior-specular-clearcoat-pbr.ts';
import { evaluateTerraGltfClearcoatDirect } from '../src/terra/gltf/materials/gltf-clearcoat.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { prepareViewerPatchGiScene, type ViewerPatchGiDirectLight } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { createTerraPatchGiGlbSceneController } from '../src/terra/gi/patch/patch-gi-glb-controller.ts';
import {
  createTerraPatchGiPbrMultiLightLinearShader,
  createTerraPatchGiPbrMultiLightSdrShader,
  composeTerraPbrMultiLightShader,
  packTerraPatchGiPbrDirectLights,
  snapshotTerraPatchGiPbrBridgeLightOptions,
  submitTerraPatchGiPbrBridgeFrame,
  validateTerraPatchGiPbrBridgeLimits,
  TerraPatchGiPbrBridgeError,
} from '../src/terra/gi/patch/patch-gi-pbr-bridge.ts';
import type { TerraPatchGiGlbGpuFrameCoordinator } from '../src/terra/gi/patch/patch-gi-glb-gpu-frame-coordinator.ts';

test('ranged point lights are preserved by GI snapshots and direct shading packets', () => {
  const light: ViewerPatchGiDirectLight = {
    kind: 'point', light: { position: [1, 2, 3], intensity: [2, 3, 4], range: 5 },
  };
  const copied = snapshotTerraPatchGiPbrBridgeLightOptions({ directLights: [light] }).directLights!;
  assert.equal(copied[0]!.kind === 'point' && copied[0]!.light.range, 5);
  const packet = packTerraPatchGiPbrDirectLights(copied);
  assert.equal(packet.data[6], 5);
  assert.throws(() => packTerraPatchGiPbrDirectLights([{ ...light, light: { ...light.light, range: 0 } }]), /range/);
  assert.throws(() => packTerraPatchGiPbrDirectLights([{ ...light, light: { ...light.light, range: 1e-4 } }]), /range/);
  assert.throws(() => snapshotTerraPatchGiPbrBridgeLightOptions({ directLights: [{ ...light, light: { ...light.light, range: 1e-5 } }] }, true), /range/);
  assert.ok(packTerraPatchGiPbrDirectLights([{ ...light, light: { ...light.light, range: 0.000101 } }]).data[6]! > 0);
  const shader = createTerraPatchGiPbrMultiLightSdrShader();
  assert.match(shader, /punctualRangeAttenuation\(distance, lightRecord\.z\)/);
  assert.doesNotMatch(shader, /\b(?:let|var|const)\s+meta\b/);
});

test('linear HDR GI shader preserves bindings and separate lighting without SDR encoding', () => {
  const shader = createTerraPatchGiPbrMultiLightLinearShader();
  assert.match(shader, /@group\(3\) @binding\(0\) var<storage, read> terraPatchGiSurface/);
  assert.match(shader, /@group\(3\) @binding\(1\) var<storage, read> terraPatchGiLights/);
  assert.match(shader, /@interpolate\(flat\) patchIndex: u32/);
  assert.equal(shader.split('linearRadiance += terraPatchGiSurface[input.patchIndex].rgb;').length - 1, 1);
  assert.equal(shader.split('linearRadiance += diffuseIbl;').length - 1, 1);
  assert.match(shader, /return vec4<f32>\(linearColor, outputAlpha\);/);
  assert.match(shader, /vec3<f32>\(65504\.0\)/);
  assert.doesNotMatch(shader, /terraStaticLinearToSrgb\(linearColor\)/);
  assert.match(createTerraPatchGiPbrMultiLightSdrShader(), /terraStaticLinearToSrgb\(linearColor\)/);
});

test('GI raster adds patch radiance and diffuse SH as separate terms exactly once', () => {
  const shader = createTerraPatchGiPbrMultiLightSdrShader();
  const gi = 'linearRadiance += terraPatchGiSurface[input.patchIndex].rgb;';
  const environment = 'linearRadiance += diffuseIbl;';
  assert.equal(shader.split(gi).length - 1, 1);
  assert.equal(shader.split(environment).length - 1, 1);
  assert.ok(shader.indexOf(gi) < shader.indexOf(environment));
  assert.match(shader, /irradiance \* occlusion \* baseColorLinear \* diffuseWeight/);
});

function sceneFixture() {
  return parseStaticSceneGLB(
    createViewerPatchGiEmissiveSampleGlb(),
    undefined,
    { emissiveStrengthHandling: 'external' },
  );
}

function sourceList(): ViewerPatchGiDirectLight[] {
  return [
    { kind: 'point', light: { position: [0, 5, 0], intensity: [16, 12, 8] } },
    { kind: 'directional', light: { directionToLight: [0, 1, 0], irradiance: [1.5, 2, 2.5] } },
    { kind: 'point', light: { position: [2, 4, -1], intensity: [3, 4, 5] } },
  ];
}

test('PBR bridge packet preserves the exact ordered point/directional snapshot and bounded layout', () => {
  const lights = sourceList();
  const packet = packTerraPatchGiPbrDirectLights(lights);
  assert.equal(packet.count, 3);
  assert.equal(packet.abiVersion, 2);
  assert.equal(packet.byteLength, 16 + 3 * 48);
  assert.equal(packet.data.byteLength, packet.byteLength);
  assert.deepEqual(Array.from(packet.data.slice(0, 16)), [
    3, 2, 160, 0,
    0, 3, 0, 0, 0, 5, 0, 0, 16, 12, 8, 0,
  ]);
  assert.deepEqual(Array.from(packet.data.slice(16, 28)), [
    1, 3, 0, 0, 0, 1, 0, 0, 1.5, 2, 2.5, 0,
  ]);
  assert.deepEqual(Array.from(packet.data.slice(28, 40)), [
    0, 3, 0, 0, 2, 4, -1, 0, 3, 4, 5, 0,
  ]);
  assert.throws(() => packTerraPatchGiPbrDirectLights(Array.from({ length: 9 }, () => lights[0]!)),
    (error: unknown) => error instanceof TerraPatchGiPbrBridgeError && /cap of 8/.test(error.message));
  assert.throws(
    () => packTerraPatchGiPbrDirectLights([
      { kind: 'directional', light: { directionToLight: [0, 0.5, 0], irradiance: [1, 1, 1] } },
    ]),
    /normalized/,
  );
  assert.throws(
    () => packTerraPatchGiPbrDirectLights([
      { kind: 'point', light: { position: [0, 0, 0], intensity: [1, Number.NaN, 1] } },
    ]),
    /finite Float32 range/,
  );
});

test('spot packet uses versioned variable stride, caps encoded bytes, and preserves mixed ordering', () => {
  const spot = {
    kind: 'spot' as const,
    light: {
      type: 'spot' as const,
      position: [1, 2, 3] as const,
      emissionDirection: [0, -2, 0] as const,
      color: [0.5, 0.25, 1] as const,
      intensity: 4,
      range: 12,
      innerConeAngle: 0.2,
      outerConeAngle: 0.6,
    },
  };
  const tinySpot = { ...spot, light: { ...spot.light, range: 1e-4 } };
  assert.throws(() => packTerraPatchGiPbrDirectLights([tinySpot]), /spot range/);
  assert.throws(() => snapshotTerraPatchGiPbrBridgeLightOptions({ directLights: [tinySpot] }, true), /spot range/);
  assert.ok(packTerraPatchGiPbrDirectLights([{ ...spot, light: { ...spot.light, range: 0.000101 } }]).byteLength > 0);
  const packet = packTerraPatchGiPbrDirectLights([sourceList()[0]!, spot, sourceList()[1]!]);
  assert.equal(packet.count, 3);
  assert.equal(packet.abiVersion, 2);
  assert.equal(packet.byteLength, 16 + 48 + 64 + 48);
  assert.deepEqual(Array.from(packet.data.slice(0, 4)), [3, 2, 176, 0]);
  const spotOffset = 4 + 12;
  assert.deepEqual(Array.from(packet.data.slice(spotOffset, spotOffset + 16)), [
    2, 4, 12, Math.fround(0.2),
    1, 2, 3, Math.fround(0.6),
    0, -1, 0, 0,
    2, 1, 4, 0,
  ]);
  assert.equal(packTerraPatchGiPbrDirectLights(Array.from({ length: 6 }, () => spot)).byteLength, 400);
  assert.throws(() => packTerraPatchGiPbrDirectLights(Array.from({ length: 7 }, () => spot)), /400 bytes/);
  assert.throws(() => packTerraPatchGiPbrDirectLights([{
    ...spot,
    light: { ...spot.light, innerConeAngle: 0.3, outerConeAngle: 0.3 },
  }]), /angles|distinct/);
});

test('PBR bridge fails closed for devices below the required layout/storage contract', () => {
  const limits = {
    maxBindGroups: 4,
    maxStorageBuffersPerShaderStage: 2,
    maxStorageBufferBindingSize: 4096,
    maxBufferSize: 4096,
  };
  assert.deepEqual(validateTerraPatchGiPbrBridgeLimits(limits, 128, 8, 400), {
    surfaceBytes: 2048,
    lightBytes: 400,
  });
  const tightLimits = { ...limits, maxStorageBufferBindingSize: 400, maxBufferSize: 400 };
  assert.throws(() => validateTerraPatchGiPbrBridgeLimits(tightLimits, 1, 7), /400-byte ABI cap/,
    'the omitted byte count must conservatively account for seven 64-byte spot records');
  assert.deepEqual(validateTerraPatchGiPbrBridgeLimits(tightLimits, 1, 7, 16 + 7 * 48), {
    surfaceBytes: 16,
    lightBytes: 352,
  }, 'callers with an exact packed non-spot packet may provide its true byte length');
  assert.throws(() => validateTerraPatchGiPbrBridgeLimits(tightLimits, 1, 7, 16 + 7 * 64), /400-byte ABI cap/);
  assert.throws(() => validateTerraPatchGiPbrBridgeLimits({ ...limits, maxBindGroups: 3 }, 1, 1), /four bind groups/);
  assert.throws(() => validateTerraPatchGiPbrBridgeLimits({ ...limits, maxStorageBuffersPerShaderStage: 1 }, 1, 1), /two fragment storage buffers/);
  assert.throws(() => validateTerraPatchGiPbrBridgeLimits({ ...limits, maxStorageBufferBindingSize: 128 }, 128, 8, 400), /exceed device buffer limits/);
  assert.throws(() => validateTerraPatchGiPbrBridgeLimits(limits, 129, 8), /patchCount/);
  assert.throws(() => validateTerraPatchGiPbrBridgeLimits(limits, 1, 9), /lightCount/);
});

test('multi-light PBR shader replaces legacy direct source and adds one indirect term without albedo', () => {
  const shader = createTerraPatchGiPbrMultiLightSdrShader();
  assert.match(shader, /@group\(3\) @binding\(0\) var<storage, read> terraPatchGiSurface/);
  assert.match(shader, /@group\(3\) @binding\(1\) var<storage, read> terraPatchGiLights/);
  assert.match(shader, /for \(var index = 0u; index < count; index \+= 1u\)/);
  assert.match(shader, /distanceSquared >= 1\.0e-8/);
  assert.match(shader, /denominatorCorrection = max\(distanceSquared, 1\.0e-4\) \/ distanceSquared/);
  assert.match(shader, /radiance \* denominatorCorrection, distance, range/);
  assert.match(shader, /versionValue != 2\.0/);
  assert.match(shader, /offset \+ expectedStride > vec4Count/);
  assert.match(shader, /punctualIncidentFactor\(/);
  assert.match(shader, /punctualSpotCone/);
  assert.match(shader, /f32\(offset \* 16u\) != byteLengthValue/);
  assert.match(shader, /irradiance, 1\.0, 1024\.0/);
  assert.match(shader, /let direct = terraPatchGiPbrDirect\(/);
  assert.doesNotMatch(shader, /scene\.lightRadiance\.rgb,\s*distanceToLight/);
  assert.match(shader, /linearRadiance \+= terraPatchGiSurface\[input\.patchIndex\]\.rgb;/);
  assert.doesNotMatch(shader, /terraPatchGiSurface[^\n]*baseColorLinear/);
});

test('bounded extension shaders evaluate each source and apply clearcoat emission once', () => {
  const variants = [
    ['ior-clearcoat', composeTerraViewerIorClearcoatShader()],
    ['ior-specular', composeTerraViewerIorSpecularShader()],
    ['ior-specular-clearcoat', composeTerraViewerIorSpecularClearcoatShader()],
  ] as const;
  for (const [variant, source] of variants) {
    const shader = composeTerraPbrMultiLightShader(source, 0, variant);
    assert.match(shader, /@group\(3\) @binding\(0\) var<storage, read> terraPatchGiLights/);
    assert.equal((shader.match(/total \+= terraStaticMaterialLight\(/g) ?? []).length, 4);
    assert.match(shader, /let direct = terraPatchGiPbrDirect\(/);
    assert.doesNotMatch(shader, /scene\.lightRadiance\.rgb,\s*distanceToLight/);
    if (variant !== 'ior-specular') {
      assert.equal((shader.match(/let layeredEmission = terraGltfClearcoatDirect\(/g) ?? []).length, 1);
      assert.match(shader, /base, vec3<f32>\(0\.0\), incident, material\.clearcoatFactors/);
      assert.match(shader, /linearRadiance \+ layeredEmission/);
      assert.doesNotMatch(shader, /let clearcoatDistanceRatio/);
    } else {
      assert.match(shader, /terraGltfIorSpecularDirectLighting\(baseColor, metallic, roughness, material\.iorSpecular\.rgb/);
    }
  }
  const common = {
    clearcoatFactor: 0.7, clearcoatRoughnessFactor: 0.3,
    clearcoatNormal: [0, 0, 1] as const, viewDirection: [0, 0, 1] as const,
    lightDirection: [0, 0, 1] as const,
  };
  const a = evaluateTerraGltfClearcoatDirect({ ...common, baseLayerRadiance: [0.1, 0.2, 0.3], emissiveRadiance: [0, 0, 0], incidentRadiance: [1, 2, 3] });
  const b = evaluateTerraGltfClearcoatDirect({ ...common, baseLayerRadiance: [0.4, 0.3, 0.2], emissiveRadiance: [0, 0, 0], incidentRadiance: [2, 1, 0.5] });
  const emission = evaluateTerraGltfClearcoatDirect({ ...common, baseLayerRadiance: [0, 0, 0], emissiveRadiance: [0.2, 0.4, 0.1], incidentRadiance: [0, 0, 0] });
  const combined = evaluateTerraGltfClearcoatDirect({ ...common, baseLayerRadiance: [0.5, 0.5, 0.5], emissiveRadiance: [0.2, 0.4, 0.1], incidentRadiance: [3, 3, 3.5] });
  for (let channel = 0; channel < 3; channel += 1) {
    assert.ok(Math.abs(a.radiance[channel]! + b.radiance[channel]! + emission.radiance[channel]! - combined.radiance[channel]!) < 1e-12);
  }
});

test('actual GLB PBR geometry and GI controller share the same multi-light frame snapshot', async () => {
  const scene = sceneFixture();
  const expected = prepareViewerPatchGiScene(scene);
  const samples = expected.patches.map(patch => ({
    position: [
      Math.fround(patch.center[0] + patch.normal[0] * 0.05),
      Math.fround(patch.center[1] + patch.normal[1] * 0.05),
      Math.fround(patch.center[2] + patch.normal[2] * 0.05),
    ] as const,
    normal: patch.normal,
  }));
  const cpu = createTerraPatchGiGlbSceneController({
    historyWeight: 0,
    spatialFilter: { radius: 5, minNormalDot: -0.25 },
    surfaceInterpolation: { radius: 5, minNormalDot: -0.25 },
  });
  const lights = sourceList();
  lights[1] = {
    kind: 'directional',
    light: { directionToLight: [0, 2, 0], irradiance: [1.5, 2, 2.5] },
  };
  const expectedCpu = cpu.evaluate(scene, samples, { directLights: lights });
  let receivedOptions: unknown;
  const fakeCoordinator = {
    async submitFrame(_scene: unknown, _samples: unknown, options: unknown) {
      receivedOptions = options;
      const sourceSnapshot = cpu.evaluate(scene, samples, options as { directLights: readonly ViewerPatchGiDirectLight[] });
      return {
        frameIndex: 1,
        sceneIndex: scene.scene.index,
        directLights: sourceSnapshot.directLights,
        patchCount: sourceSnapshot.patchCount,
        blockerCount: sourceSnapshot.blockerCount,
        surfaceSampleCount: sourceSnapshot.surfaceSampleCount,
        usedTemporalHistory: false,
        sampling: 'full',
        samplesPerReceiver: 0,
        seed: null,
        surfaceRadianceBuffer: {} as GPUBuffer,
      };
    },
  } as unknown as TerraPatchGiGlbGpuFrameCoordinator;
  try {
    const bridgeFrame = await submitTerraPatchGiPbrBridgeFrame(fakeCoordinator, scene, samples, { directLights: lights });
    assert.deepEqual(receivedOptions, { directLights: expectedCpu.directLights });
    assert.deepEqual(bridgeFrame.giFrame.directLights, expectedCpu.directLights);
    assert.equal(bridgeFrame.rasterScene.patchCount, expectedCpu.patchCount);
    assert.equal(bridgeFrame.giFrame.patchCount, expectedCpu.patchCount);
    assert.equal(bridgeFrame.directLights.count, expectedCpu.directLights.length);
    assert.deepEqual(
      Array.from(bridgeFrame.directLights.data),
      Array.from(packTerraPatchGiPbrDirectLights(expectedCpu.directLights).data),
    );
    assert.equal(bridgeFrame.directLights.count, 3);
    assert.ok(expectedCpu.sourcePatchRadiance.some(value => value > 0));
    assert.ok(expectedCpu.surfaceIndirectRadiance.some(value => value > 0));

    const reversedSamples = [...samples].reverse();
    const reversedMap = Array.from({ length: samples.length }, (_, patchIndex) => samples.length - 1 - patchIndex);
    const reordered = await submitTerraPatchGiPbrBridgeFrame(
      fakeCoordinator, scene, reversedSamples, { directLights: lights, surfaceSampleIndexByPatch: reversedMap },
    );
    for (const draw of reordered.rasterScene.draws) {
      for (let triangle = 0; triangle < draw.patchCount; triangle += 1) {
        const expectedSampleIndex = samples.length - 1 - (draw.firstPatchIndex + triangle);
        assert.equal(draw.patchIndices[triangle * 3], expectedSampleIndex);
        assert.equal(draw.patchIndices[triangle * 3 + 1], expectedSampleIndex);
        assert.equal(draw.patchIndices[triangle * 3 + 2], expectedSampleIndex);
      }
    }

    let coordinatorCalls = 0;
    const countingCoordinator = {
      async submitFrame() { coordinatorCalls += 1; throw new Error('must not submit'); },
    } as unknown as TerraPatchGiGlbGpuFrameCoordinator;
    await assert.rejects(
      () => submitTerraPatchGiPbrBridgeFrame(countingCoordinator, scene, samples.slice(1), { directLights: lights }),
      /exactly one surface sample per raster patch/,
    );
    await assert.rejects(
      () => submitTerraPatchGiPbrBridgeFrame(countingCoordinator, scene, samples, {
        directLights: lights,
        surfaceSampleIndexByPatch: new Array(samples.length).fill(0),
      }),
      /bijection/,
    );
    assert.equal(coordinatorCalls, 0);
  } finally {
    cpu.dispose();
  }
});
