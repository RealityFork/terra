import {
  composeTerraGltfClearcoatShader,
  evaluateTerraGltfClearcoatDirect,
  type TerraGltfClearcoatInput,
} from '../src/terra/gltf/materials/gltf-clearcoat.ts';
import { composeTerraPbrLightingShader } from '../src/terra/lighting/pbr-lighting.ts';

interface FixtureCase {
  readonly name: string;
  readonly baseColor: readonly [number, number, number];
  readonly metallic: number;
  readonly baseRoughness: number;
  readonly clearcoatInput: TerraGltfClearcoatInput;
  readonly faceOn: boolean;
}

const cases: readonly FixtureCase[] = [
  {
    name: 'dielectric/base-roughness-0.5/coat-roughness-0.3',
    baseColor: [0.8, 0.4, 0.2],
    metallic: 0,
    baseRoughness: 0.5,
    clearcoatInput: {
      baseLayerRadiance: [0, 0, 0],
      emissiveRadiance: [0.02, 0.04, 0.06],
      incidentRadiance: [1, 0.75, 0.5],
      clearcoatFactor: 0.6,
      clearcoatTextureR: 0.5,
      clearcoatRoughnessFactor: 0.4,
      clearcoatRoughnessTextureG: 0.75,
      clearcoatNormal: [0, 0, 1],
      viewDirection: [0, 0, 1],
      lightDirection: [0, 0, 1],
    },
    faceOn: true,
  },
  {
    name: 'metal/base-roughness-0.2/coat-roughness-0.4',
    baseColor: [0.15, 0.5, 0.9],
    metallic: 1,
    baseRoughness: 0.2,
    clearcoatInput: {
      baseLayerRadiance: [0, 0, 0],
      emissiveRadiance: [0.01, 0.015, 0.02],
      incidentRadiance: [0.7, 0.8, 1],
      clearcoatFactor: 0.9,
      clearcoatTextureR: 0.8,
      clearcoatRoughnessFactor: 0.8,
      clearcoatRoughnessTextureG: 0.5,
      clearcoatNormal: [0, 0, 1],
      viewDirection: [0, 0, 1],
      lightDirection: [0, 0, 1],
    },
    faceOn: true,
  },
  {
    name: 'mixed-metallic/zero-clearcoat-roughness-floor',
    baseColor: [0.65, 0.35, 0.1],
    metallic: 0.35,
    baseRoughness: 0.7,
    clearcoatInput: {
      baseLayerRadiance: [0, 0, 0],
      emissiveRadiance: [0, 0, 0],
      incidentRadiance: [0.6, 0.7, 0.8],
      clearcoatFactor: 1,
      clearcoatTextureR: 1,
      clearcoatRoughnessFactor: 0,
      clearcoatRoughnessTextureG: 1,
      clearcoatNormal: [0, 0, 1],
      viewDirection: [0, 0, 1],
      lightDirection: [0, 0, 1],
    },
    faceOn: true,
  },
  {
    name: 'same-base/high-clearcoat-roughness',
    baseColor: [0.65, 0.35, 0.1],
    metallic: 0.35,
    baseRoughness: 0.7,
    clearcoatInput: {
      baseLayerRadiance: [0, 0, 0],
      emissiveRadiance: [0, 0, 0],
      incidentRadiance: [0.6, 0.7, 0.8],
      clearcoatFactor: 1,
      clearcoatTextureR: 1,
      clearcoatRoughnessFactor: 1,
      clearcoatRoughnessTextureG: 1,
      clearcoatNormal: [0, 0, 1],
      viewDirection: [0, 0, 1],
      lightDirection: [0, 0, 1],
    },
    faceOn: true,
  },
  {
    name: 'grazing-view-fresnel-layer',
    baseColor: [0.4, 0.7, 0.2],
    metallic: 0.25,
    baseRoughness: 0.45,
    clearcoatInput: {
      baseLayerRadiance: [0.2, 0.3, 0.4],
      emissiveRadiance: [0.04, 0.03, 0.02],
      incidentRadiance: [0.5, 0.8, 1],
      clearcoatFactor: 0.85,
      clearcoatTextureR: 1,
      clearcoatRoughnessFactor: 0.35,
      clearcoatRoughnessTextureG: 0.8,
      clearcoatNormal: [0, 0, 1],
      viewDirection: [0.999847695, 0, 0.017452406],
      lightDirection: [0, 0, 1],
    },
    faceOn: false,
  },
];

const outputCount = cases.length;

function pbrCall(fixture: FixtureCase): string {
  const input = fixture.clearcoatInput;
  const normal = input.clearcoatNormal;
  const view = input.viewDirection;
  const light = input.lightDirection;
  return `terraPbrDirectLighting(
      vec3<f32>(${fixture.baseColor.join(', ')}),
      ${fixture.metallic},
      ${fixture.baseRoughness},
      vec3<f32>(${normal.join(', ')}),
      vec3<f32>(${view.join(', ')}),
      vec3<f32>(${light.join(', ')}),
      vec3<f32>(1.0),
      1.0,
      10.0
    )`;
}

function clearcoatCall(fixture: FixtureCase): string {
  const input = fixture.clearcoatInput;
  const normal = input.clearcoatNormal;
  const view = input.viewDirection;
  const light = input.lightDirection;
  const baseRadiance = fixture.faceOn
    ? pbrCall(fixture)
    : 'vec3<f32>(0.2, 0.3, 0.4)';
  return `terraGltfClearcoatDirect(
      ${baseRadiance},
      vec3<f32>(${input.emissiveRadiance.join(', ')}),
      vec3<f32>(${input.incidentRadiance.join(', ')}),
      ${input.clearcoatFactor ?? 0},
      ${input.clearcoatTextureR ?? 1},
      ${input.clearcoatRoughnessFactor ?? 0},
      ${input.clearcoatRoughnessTextureG ?? 1},
      vec3<f32>(${normal.join(', ')}),
      vec3<f32>(${view.join(', ')}),
      vec3<f32>(${light.join(', ')})
    )`;
}

function independentFaceOnBase(fixture: FixtureCase): readonly [number, number, number] {
  const baseColor = fixture.baseColor;
  const metallic = fixture.metallic;
  const baseAlpha = Math.max(fixture.baseRoughness ** 2, 0.0025);
  const f0 = baseColor.map((channel) => 0.04 * (1 - metallic) + channel * metallic);
  const baseAlphaSquared = baseAlpha ** 2;
  const baseDistribution = 1 / (Math.PI * baseAlphaSquared);
  const baseSpecular = f0.map((value) => value * baseDistribution * 0.25);
  const baseDiffuse = baseColor.map((channel, index) =>
    Math.max(channel, 0) * (1 - f0[index]!) * (1 - metallic) / Math.PI);
  const rangeAttenuation = (1 - (1 / 10) ** 4) ** 2;
  return baseColor.map((_, index) =>
    (baseDiffuse[index]! + baseSpecular[index]!) * rangeAttenuation) as unknown as readonly [number, number, number];
}

function independentFaceOnExpected(fixture: FixtureCase): readonly [number, number, number] {
  const input = fixture.clearcoatInput;
  const baseRadiance = independentFaceOnBase(fixture);
  const coatFactor = (input.clearcoatFactor ?? 0) * (input.clearcoatTextureR ?? 1);
  const coatRoughness = (input.clearcoatRoughnessFactor ?? 0) *
    (input.clearcoatRoughnessTextureG ?? 1);
  const coatAlpha = Math.max(coatRoughness ** 2, 0.0025);
  const coatAlphaSquared = coatAlpha ** 2;
  const coatBrdf = 1 / (4 * Math.PI * coatAlphaSquared);
  const layerWeight = coatFactor * 0.04;
  return [0, 1, 2].map((index) =>
    (baseRadiance[index]! + input.emissiveRadiance[index]!) * (1 - layerWeight) +
    input.incidentRadiance[index]! * coatBrdf * layerWeight) as unknown as readonly [number, number, number];
}

function shaderBody(): string {
  const assignments = cases.map((fixture, index) =>
    `  results.values[${index}] = vec4<f32>(${clearcoatCall(fixture)}, 1.0);`).join('\n');
  return `
struct Results { values: array<vec4<f32>>, }
@group(0) @binding(0) var<storage, read_write> results: Results;
@compute @workgroup_size(1)
fn main() {
${assignments}
}
`;
}

function assertClose(actual: number, expected: number, label: string): void {
  const tolerance = 2e-4 + Math.abs(expected) * 3e-5;
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    throw new Error(label + ': expected ' + expected + ', got ' + actual + ', tolerance ' + tolerance);
  }
}

export async function runTerraGltfClearcoatGpuFixture(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let output: GPUBuffer | undefined;
  let staging: GPUBuffer | undefined;
  try {
    const code = composeTerraGltfClearcoatShader(
      composeTerraPbrLightingShader(shaderBody()),
    );
    const module = device.createShaderModule({ label: 'glTF clearcoat GPU fixture', code });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length > 0) {
      throw new Error('WGSL compilation failed: ' +
        errors.map((message) => `line ${message.lineNum}: ${message.message}`).join('; '));
    }
    const pipeline = await device.createComputePipelineAsync({
      label: 'glTF clearcoat compute fixture',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    output = device.createBuffer({
      label: 'glTF clearcoat fixture output',
      size: outputCount * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    staging = device.createBuffer({
      label: 'glTF clearcoat fixture readback',
      size: outputCount * 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const encoder = device.createCommandEncoder({ label: 'glTF clearcoat fixture' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: output } }],
    }));
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(output, 0, staging, 0, outputCount * 16);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(staging.getMappedRange().slice(0));

    for (let index = 0; index < cases.length; index += 1) {
      const fixture = cases[index]!;
      const gpuRgb = [actual[index * 4]!, actual[index * 4 + 1]!, actual[index * 4 + 2]!] as const;
      const cpuInput = {
        ...fixture.clearcoatInput,
        baseLayerRadiance: fixture.faceOn
          ? independentFaceOnBase(fixture)
          : fixture.clearcoatInput.baseLayerRadiance,
      };
      const cpu = evaluateTerraGltfClearcoatDirect(cpuInput).radiance;
      for (let channel = 0; channel < 3; channel += 1) {
        assertClose(gpuRgb[channel]!, cpu[channel]!, fixture.name + ' CPU/GPU channel ' + channel);
        if (fixture.faceOn) {
          assertClose(gpuRgb[channel]!, independentFaceOnExpected(fixture)[channel]!,
            fixture.name + ' analytical channel ' + channel);
        }
      }
      if (actual[index * 4 + 3] !== 1) throw new Error(fixture.name + ': invalid alpha marker');
    }
    const lowRoughness = actual[2 * 4]!;
    const highRoughness = actual[3 * 4]!;
    if (!(lowRoughness > highRoughness)) {
      throw new Error('lower clearcoat roughness should have a sharper, higher face-on lobe');
    }
    return 'PASS: dielectric and metallic base layers, low/high clearcoat roughness, and grazing Fresnel case match CPU and analytical face-on references.';
  } finally {
    if (staging?.mapState === 'mapped') staging.unmap();
    output?.destroy();
    staging?.destroy();
    device.destroy();
  }
}
