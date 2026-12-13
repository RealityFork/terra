import { composeTerraPbrLightingShader } from '../../../../src/terra/lighting/pbr-lighting.ts';
import { composeTerraGltfClearcoatShader, evaluateTerraGltfClearcoatDirect } from '../../../../src/terra/gltf/materials/gltf-clearcoat.ts';
import { composeTerraGltfSheenShader, evaluateTerraGltfSheenDirect } from '../../../../src/terra/gltf/materials/gltf-sheen.ts';
import { clearcoat, dielectric, referenceDirectLight, sheen, type DirectLight, type Vec3 } from './reference.ts';
import { checkLighting, type LightingProbe } from './readback.ts';

function scalar(value: number) {
  if (!Number.isFinite(value)) throw new Error('Invalid WGSL test input');
  return Number.isInteger(value) ? value.toFixed(1) : String(value);
}

function call(fn: string, ...args: (Vec3 | number | 'bitcast<f32>(nanBits)')[]) {
  const values = args.map(value => {
    if (typeof value === 'string') return value;
    if (typeof value === 'number') return scalar(value);
    return 'vec3f(' + value.map(scalar).join(', ') + ')';
  });
  return fn + '(' + values.join(', ') + ')';
}

function direct(name: string, input: DirectLight, relative = 0): LightingProbe {
  const distance = Number.isNaN(input.distanceToLight) ? 'bitcast<f32>(nanBits)' : input.distanceToLight;
  const expected = referenceDirectLight(input);
  const black = expected.every(value => value === 0);
  return {
    name, expected, absolute: black ? 0 : 2e-5, relative,
    expression: call('terraPbrDirectLighting', input.baseColor, input.metallic, input.roughness, input.normal,
      input.viewDirection, input.lightDirection, input.lightRadiance, distance, input.lightRange),
  };
}

export async function checkDirectLighting(device: GPUDevice) {
  const base: DirectLight = {
    ...dielectric, baseColor: [0.72, 0.38, 0.16], roughness: 0.72, lightRadiance: [1.2, 0.9, 0.5],
  };
  const variations = {
    near: {}, far: { distanceToLight: 2 }, edge: { distanceToLight: 10 }, outside: { distanceToLight: 10.25 },
    behind: { lightDirection: [0, 0, -1] }, dark: { lightRadiance: [0, 0, 0] }, disabled: { lightRange: 0 },
    smooth: { roughness: 0.25 }, rough: { roughness: 0.9 }, metal: { metallic: 1 },
    peak: { metallic: 1, roughness: 0.05 }, invalid: { distanceToLight: NaN },
  } satisfies Record<string, Partial<DirectLight>>;
  const names = Object.keys(variations) as (keyof typeof variations)[];
  const probes = names.map(name => direct(name, { ...base, ...variations[name] }, 3e-4));
  probes.push(
    direct('dielectric near', dielectric),
    direct('dielectric far', { ...dielectric, distanceToLight: 2 }),
    direct('dielectric range edge', { ...dielectric, distanceToLight: 10 }),
    direct('dielectric runtime NaN', { ...dielectric, distanceToLight: NaN }),
  );
  const values = await checkLighting(device, 'PBR direct light', composeTerraPbrLightingShader, probes);
  const red = (name: keyof typeof variations) => values[4 * names.indexOf(name)];
  const near = (1 - (1 / 10) ** 4) ** 2;
  const far = (1 - (2 / 10) ** 4) ** 2;
  if (Math.abs(red('far') / red('near') - far / near / 4) >= 5e-4) throw new Error('Unexpected inverse-square falloff');
  if (red('smooth') <= red('rough')) throw new Error('Expected a stronger smooth highlight');
  if (!(red('rough') > red('metal') && red('metal') > 0)) throw new Error('Unexpected metallic response');
  const peak = 0.25 * 0.72 * 1.2 * near / (Math.PI * 0.05 ** 4);
  if (Math.abs(red('peak') - peak) > 2e-5 + 3e-4 * peak) throw new Error('GGX peak lost precision');
  return probes.map(probe => probe.name);
}

export async function checkClearcoat(device: GPUDevice) {
  const grazing: typeof clearcoat = {
    ...clearcoat, clearcoatFactor: 1, clearcoatTextureR: 1,
    clearcoatRoughnessFactor: 0.4, clearcoatRoughnessTextureG: 0.75,
    incidentRadiance: [0, 0, 0], viewDirection: [1, 0, 0],
  };
  const probes = [clearcoat, grazing].map(input => ({
    name: input === clearcoat ? 'clearcoat face-on' : 'clearcoat grazing',
    expected: evaluateTerraGltfClearcoatDirect(input).radiance,
    expression: call('terraGltfClearcoatDirect', input.baseLayerRadiance, input.emissiveRadiance,
      input.incidentRadiance, input.clearcoatFactor, input.clearcoatTextureR, input.clearcoatRoughnessFactor,
      input.clearcoatRoughnessTextureG, input.clearcoatNormal, input.viewDirection, input.lightDirection),
    absolute: 2e-4,
  }));
  await checkLighting(device, 'glTF clearcoat', composeTerraGltfClearcoatShader, probes);
  return probes.map(probe => probe.name);
}

export async function checkSheen(device: GPUDevice) {
  const expected = evaluateTerraGltfSheenDirect(sheen);
  const probe = {
    name: 'sheen with CPU directional albedo', expected: expected.radiance,
    expression: call('terraGltfSheenDirect', sheen.baseLayerRadiance, sheen.incidentRadiance,
      sheen.sheenColor, sheen.sheenRoughness, sheen.normal, sheen.viewDirection, sheen.lightDirection,
      expected.directionalAlbedoView, expected.directionalAlbedoLight),
    absolute: 3e-4, relative: 3e-5,
  };
  await checkLighting(device, 'glTF sheen', composeTerraGltfSheenShader, [probe]);
  return [probe.name];
}
