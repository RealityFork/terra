import { parseStaticGLB } from '../../../src/terra/gltf/gltf-static-mesh.ts';
import { extractGltfPatchGiGeometry, type GltfPatchGiPrimitiveInstance } from '../../../src/terra/gltf/gltf-patch-gi.ts';
import {
  evaluateTerraPointLightAtPatch,
  solveTerraDiffusePatchGiCpu,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../../../src/terra/gi/patch/patch-diffuse-gi.ts';
import { createTerraPatchDiffuseGiGpuPass } from '../../../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';

function generatedValidGlb(): Uint8Array {
  const bin = new Uint8Array(120);
  const view = new DataView(bin.buffer);
  const positions = [
    [-0.8, -0.7, 0], [0.8, -0.7, 0], [0, 0.8, 0],
    [-0.8, -0.7, 2], [0, 0.8, 2], [0.8, -0.7, 2],
    [-1, -1, 1], [1, -1, 1], [0, 1, 1],
  ];
  positions.forEach((p, vertex) => p.forEach((component, axis) => view.setFloat32(vertex * 12 + axis * 4, component, true)));
  bin.set([0, 1, 2], 108);
  bin.set([3, 4, 5], 111);
  bin.set([6, 7, 8], 114);
  const json = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0, 1, 2] }],
    nodes: [{ mesh: 0 }, { mesh: 1 }, { mesh: 2 }],
    buffers: [{ byteLength: 117 }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 108, target: 34962 },
      { buffer: 0, byteOffset: 108, byteLength: 3, target: 34963 },
      { buffer: 0, byteOffset: 111, byteLength: 3, target: 34963 },
      { buffer: 0, byteOffset: 114, byteLength: 3, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 9, type: 'VEC3', min: [-1, -1, 0], max: [1, 1, 2] },
      { bufferView: 1, componentType: 5121, count: 3, type: 'SCALAR' },
      { bufferView: 2, componentType: 5121, count: 3, type: 'SCALAR' },
      { bufferView: 3, componentType: 5121, count: 3, type: 'SCALAR' },
    ],
    materials: [
      { pbrMetallicRoughness: { baseColorFactor: [0.82, 0.28, 0.12, 1], metallicFactor: 0, roughnessFactor: 1 }, alphaMode: 'OPAQUE', doubleSided: false, emissiveFactor: [0, 0, 0] },
      { pbrMetallicRoughness: { baseColorFactor: [0.18, 0.42, 0.88, 1], metallicFactor: 0, roughnessFactor: 1 }, alphaMode: 'OPAQUE', doubleSided: false, emissiveFactor: [0, 0, 0] },
      { pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1], metallicFactor: 0, roughnessFactor: 1 }, alphaMode: 'OPAQUE', doubleSided: false, emissiveFactor: [0, 0, 0] },
    ],
    meshes: [
      { primitives: [{ attributes: { POSITION: 0 }, indices: 1, material: 0 }] },
      { primitives: [{ attributes: { POSITION: 0 }, indices: 2, material: 1 }] },
      { primitives: [{ attributes: { POSITION: 0 }, indices: 3, material: 2 }] },
    ],
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = (jsonBytes.length + 3) & ~3;
  const binLength = (bin.length + 3) & ~3;
  const glb = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
  const output = new DataView(glb.buffer);
  output.setUint32(0, 0x46546c67, true);
  output.setUint32(4, 2, true);
  output.setUint32(8, glb.length, true);
  output.setUint32(12, jsonLength, true);
  output.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  output.setUint32(binHeader, binLength, true);
  output.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(bin, binHeader + 8);
  return glb;
}

function preparedSources(primitives: ReturnType<typeof parseStaticGLB>['primitives'], materials: ReturnType<typeof parseStaticGLB>['materials']): GltfPatchGiPrimitiveInstance[] {
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  return primitives.map((primitive, index) => {
    if (primitive.materialIndex === undefined) throw new Error('Generated GLB primitive is missing its material');
    const material = materials[primitive.materialIndex];
    if (!material) throw new Error('Generated GLB references a missing material');
    return {
      primitive,
      material,
      worldMatrix: identity,
      isStatic: true,
      hasMaterialTextures: false,
      hasUnsupportedMaterialExtensions: false,
      hasSkin: false,
      hasMorphTargets: false,
      role: index < 2 ? 'patch' : 'blocker',
    };
  });
}

type Sample = { label: string; light: readonly [number, number, number]; withBlocker: boolean };
const samples: readonly Sample[] = [
  { label: 'light position A, clear exchange', light: [0, 0, 0.55], withBlocker: false },
  { label: 'light position B, clear exchange', light: [0.65, 0, 0.55], withBlocker: false },
  { label: 'light position A, explicit blocker', light: [0, 0, 0.55], withBlocker: true },
];
const lightIntensity = [12, 10, 8] as const;
const surfaceTriangleCount = 2;

function patchSourcesAtLight(
  patches: readonly TerraDiffusePatch[],
  lightPosition: readonly [number, number, number],
  directVisibilityTriangles: readonly TerraGiTriangle[],
): TerraDiffusePatch[] {
  return patches.map((patch) => ({
    ...patch,
    radiance: evaluateTerraPointLightAtPatch(
      patch,
      { position: lightPosition, intensity: lightIntensity },
      directVisibilityTriangles,
    ),
  }));
}

function assertGpuMatchesCpu(gpu: Float32Array, cpu: Float32Array, label: string): void {
  for (let patch = 0; patch < cpu.length / 3; patch += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      const expected = cpu[patch * 3 + channel]!;
      const actual = gpu[patch * 4 + channel]!;
      const tolerance = Math.max(2e-5, Math.abs(expected) * 2e-4);
      if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
        throw new Error(label + ' patch ' + patch + ' channel ' + channel +
          ': GPU=' + actual + ', CPU=' + expected + ', tolerance=' + tolerance);
      }
    }
  }
}

export async function runGltfPatchGiGpuIntegrationFixture(): Promise<string> {
  const parsed = parseStaticGLB(generatedValidGlb());
  if (parsed.primitives.length !== 3 || parsed.materials.length !== 3) {
    throw new Error('Generated GLB did not decode the expected three OPAQUE dielectric primitives/materials');
  }
  const sources = preparedSources(parsed.primitives, parsed.materials);
  const extracted = extractGltfPatchGiGeometry(sources);
  if (extracted.patches.length !== 2 || extracted.triangles.length !== 3) {
    throw new Error('Extractor did not return two surface patches plus the explicit blocker');
  }
  if (extracted.patches[0]!.normal[2] !== 1 || extracted.patches[1]!.normal[2] !== -1) {
    throw new Error('Generated GLB patch winding did not produce opposing world normals');
  }

  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let pass: Awaited<ReturnType<typeof createTerraPatchDiffuseGiGpuPass>> | undefined;
  let readback: GPUBuffer | undefined;
  const diagnostics: string[] = [];
  device.addEventListener('uncapturederror', (event) => diagnostics.push((event as GPUUncapturedErrorEvent).error.message));
  try {
    pass = await createTerraPatchDiffuseGiGpuPass(device, extracted.patches.length, extracted.triangles.length);
    readback = device.createBuffer({
      label: 'fixture-only GLB patch GI readback',
      size: pass.capacity.outputBufferBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const cpuResults: Float32Array[] = [];
    const lines: string[] = [];
    for (const sample of samples) {
      const activeTriangles = sample.withBlocker
        ? extracted.triangles
        : extracted.triangles.slice(0, surfaceTriangleCount);
      const directTriangles = extracted.triangles.slice(0, surfaceTriangleCount);
      const patches = patchSourcesAtLight(extracted.patches, sample.light, directTriangles);
      const cpu = solveTerraDiffusePatchGiCpu(patches, activeTriangles);
      cpuResults.push(cpu);

      const output = pass.encode(patches, activeTriangles);
      const encoder = device.createCommandEncoder({ label: sample.label + ' fixture readback encoder' });
      encoder.copyBufferToBuffer(output, 0, readback, 0, pass.capacity.outputBufferBytes);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const gpu = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      assertGpuMatchesCpu(gpu, cpu, sample.label);
      lines.push('PASS ' + sample.label + ' · GLB parser → extractor → GPU pass agrees with CPU');
    }
    if (diagnostics.length > 0) throw new Error('GPU diagnostic: ' + diagnostics.join('; '));
    if (![...cpuResults[0]!].some((value, i) => Math.abs(value - cpuResults[1]![i]!) > 1e-5)) {
      throw new Error('Moving the point light did not change the indirect RGB output');
    }
    if (![...cpuResults[0]!].some((value, i) => Math.abs(value - cpuResults[2]![i]!) > 1e-5)) {
      throw new Error('The explicit GLB blocker did not alter at least one indirect RGB component');
    }
    lines.push('PASS light movement changes indirect RGB; the GLB blocker changes the same-light result');
    return lines.join('\\n');
  } finally {
    try { if (readback?.mapState === 'mapped') readback.unmap(); } catch {}
    try { readback?.destroy(); } catch {}
    pass?.dispose();
    try { device.destroy(); } catch {}
  }
}

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
void runGltfPatchGiGpuIntegrationFixture()
  .then((message) => {
    status.textContent = message;
    status.dataset.state = 'pass';
  })
  .catch((error: unknown) => {
    status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
    status.dataset.state = 'fail';
  });
