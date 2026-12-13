import {
  Node,
  clusterTriangleMesh,
  createClusterCullGpuResources,
  createClusterIndexWorkgroupCompactionResources,
  parseGLB,
  resolveLocalGltfFilesToGlb,
  resolveGltfFileListPackage,
  createTerraMaskAlphaMipChain,
  type GltfLocalResourceFile,
  type GltfPackageFileList,
  type TerraMaskAlphaMipOptions,
  evaluatePunctualLighting,
  createGltfPunctualLightGpuBuffer,
  prepareGltfPunctualLightGpuData,
  evaluateGltfPunctualPbrDirectSum,
  type TerraGltfPunctualPbrMaterial,
  type TerraGltfPunctualLightGpuBuffer,
  type PunctualLighting,
  type TerraBloomOptions,
  type ClusterCullInput,
  type TerraDeviceOptions,
  SsaoGpuPass,
  validateSsaoGpuSize,
  createTerraBloomGpuResources,
  createEdgeAaGpuPass,
  validateEdgeAaGpuConfig,
  createGpuTimingProfiler,
  createTerraPatchDiffuseGiGpuPass,
  validateTerraPatchGiGpuCapacity,
  createTerraTemporalHistoryGpu,
  accumulateTerraTemporalRadiance,
  type SsaoInput,
  type SsaoOptions,
  type TerraBloomGpuConfig,
  type EdgeAaGpuConfig,
  type GpuTimingOptions,
  type TerraDiffusePatch,
  type TerraGiTriangle,
  type TerraTemporalHistoryGpuConfig,
  type TerraTemporalRadianceFrame,
  type TerraTemporalAccumulationOptions,
  createTerraParticleSimulation,
  createTerraParticleEmitterSimulation,
  validateTerraParticleConfig,
  validateTerraParticleStep,
  TerraParticleError,
  type TerraParticleLimits,
  type TerraParticleEmitterSimulation,
  createTerraParticleCompactor,
  validateTerraParticleCompactionCapacity,
  TerraParticleCompactionError,
  type TerraParticleCompactionLimits,
  type TerraParticleCompactor,
  createTerraParticleEmitter,
  sampleTerraParticleSpawn,
  validateTerraParticleEmitterConfig,
  TerraParticleEmitterConfigError,
  type TerraParticleEmitterConfig,
  type TerraParticleSpawnSample,
  type TerraStaticGlbRendererFrame,
} from '@realityfork/terra';
import { createTerraStaticGlbRenderer as createStandaloneRenderer } from '@realityfork/terra/render';
import { createApp } from '@realityfork/terra/runtime';
import { createTerraEcsWorld, defineTerraComponent } from '@realityfork/terra/ecs';
import { createTwoDynamicPatchGiLightExample } from './fixtures/two-dynamic-patch-gi-lights.js';

const app = createApp();
const world = app.root.own(createTerraEcsWorld(), world => world.dispose());
const position = defineTerraComponent<{ x: number }>('position');
world.set(world.createEntity(), position, { x: 1 });
app.dispose();
void createStandaloneRenderer;

const node = new Node('built-package consumer').setLocalTRS(0, 0, 0, 0, 0, 0, 1);
node.name = 'verified against package declarations';
const alphaMipOptions: TerraMaskAlphaMipOptions = { maxMipTexels: 16 };
const alphaMipPreview = createTerraMaskAlphaMipChain([1, 0, 1, 0], 2, 2, 0.5, alphaMipOptions);
const localResources: readonly GltfLocalResourceFile[] = [];
const packageFileList: GltfPackageFileList = { length: 0 };
void resolveLocalGltfFilesToGlb; void resolveGltfFileListPackage; void alphaMipPreview;
void localResources; void packageFileList;
const light: PunctualLighting = { type: 'directional', color: [1, 1, 1], intensity: 1, emissionDirection: [0, -1, 0] };
const bloomOptions: TerraBloomOptions = { threshold: 1, knee: 0.5, intensity: 0.5, radius: 1 };
void evaluatePunctualLighting(light, [0, 0, 0]); void bloomOptions;
const punctualPbrMaterial: TerraGltfPunctualPbrMaterial = { baseColor: [0.7, 0.4, 0.2], metallic: 0.25, roughness: 0.6 };
void evaluateGltfPunctualPbrDirectSum([light], [0, 0, 0], [0, 1, 0], [0, 1, 0], punctualPbrMaterial);
const punctualLightDocument = {
  extensionsUsed: ['KHR_lights_punctual'],
  extensions: { KHR_lights_punctual: { lights: [{ type: 'directional', intensity: 1 }] } },
  nodes: [{ extensions: { KHR_lights_punctual: { light: 0 } } }],
};
function compileImportedLightGpuApi(device: GPUDevice): void {
  const world = [new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1])];
  void prepareGltfPunctualLightGpuData(punctualLightDocument, world, 1);
  const resource: Promise<TerraGltfPunctualLightGpuBuffer> =
    createGltfPunctualLightGpuBuffer(device, punctualLightDocument, world, { capacity: 1 });
  void resource;
}
const deviceOptions: TerraDeviceOptions = { requiredFeatures: [] };
const cluster: ClusterCullInput = { center: [0, 0, 0], radius: 1, firstIndex: 0, indexCount: 3 };
const planes: readonly (readonly [number, number, number, number])[] = [
  [1, 0, 0, 1], [-1, 0, 0, 1],
  [0, 1, 0, 1], [0, -1, 0, 1],
  [0, 0, 1, 1], [0, 0, -1, 1],
];
function compileGpuApi(device: GPUDevice, indices: Uint32Array): void {
  void createClusterCullGpuResources(device, [cluster], planes);
  void createClusterIndexWorkgroupCompactionResources(device, indices, [cluster], planes);
}
const mesh = clusterTriangleMesh(
  new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
  new Uint32Array([0, 1, 2]),
  { maxTriangles: 1 },
);
const parsed = parseGLB(new Uint8Array(0));
const ssaoOptions: SsaoOptions = { radius: 0.5, bias: 0.01 };
const ssaoInput: SsaoInput = {
  width: 1, height: 1, depth: new Float32Array([1]), normals: new Float32Array([0, 0, 0]),
  projection: new Float32Array(16), inverseProjection: new Float32Array(16),
};
const bloomGpuConfig: Omit<TerraBloomGpuConfig, 'inputBuffer'> = {
  width: 2, height: 2, inputFormat: 'rgba32float', outputFormat: 'rgba32float',
  options: bloomOptions,
};
const edgeGpuConfig: EdgeAaGpuConfig = { width: 1, height: 1, colorSpace: 'linear' };
const timingOptions: GpuTimingOptions = { maxPasses: 4 };
const patch: TerraDiffusePatch = {
  center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [1, 1, 1], radiance: [0, 0, 0],
};
const triangle: TerraGiTriangle = { a: [0, 0, 0], b: [1, 0, 0], c: [0, 1, 0] };
function compileExperimentalGpuApi(device: GPUDevice, inputBuffer: GPUBuffer): void {
  void SsaoGpuPass.create(device, 1, 1);
  void createTerraBloomGpuResources(device, { ...bloomGpuConfig, inputBuffer, options: bloomOptions });
  void createEdgeAaGpuPass(device, edgeGpuConfig);
  void createGpuTimingProfiler(device, timingOptions);
  void createTerraPatchDiffuseGiGpuPass(device, 1, 1);
  void validateSsaoGpuSize(1, 1, {
    maxBufferSize: 1024, maxStorageBufferBindingSize: 1024, maxUniformBufferBindingSize: 256,
    maxComputeWorkgroupsPerDimension: 1, maxStorageBuffersPerShaderStage: 3,
  });
  void validateEdgeAaGpuConfig(edgeGpuConfig);
  void validateTerraPatchGiGpuCapacity(1, 1);
}
function compileTemporalHistoryApi(device: GPUDevice, config: TerraTemporalHistoryGpuConfig): void {
  void createTerraTemporalHistoryGpu(device, config);
}
const temporalFrame: TerraTemporalRadianceFrame = {
  width: 1, height: 1, radiance: new Float32Array([1, 1, 1, 1]),
  depth: new Float32Array([0.5]), normals: new Float32Array([0, 0, 1]),
};
const temporalOptions: TerraTemporalAccumulationOptions = { historyWeight: 0.8 };
void accumulateTerraTemporalRadiance({ current: temporalFrame }, temporalOptions);
const packageEmitterConfig: TerraParticleEmitterConfig = {
  seed: 1, shape: 'point', origin: [0, 0, 0], radius: 0, direction: [0, 1, 0],
  speed: { min: 1, max: 2 }, lifetime: { min: 1, max: 2 },
};
const packageEmitterSample: TerraParticleSpawnSample = createTerraParticleEmitter(packageEmitterConfig).sample(5);
function compileParticleGpuApi(device: GPUDevice, stateBuffer: GPUBuffer, limits: TerraParticleLimits, compactionLimits: TerraParticleCompactionLimits): void {
  void createTerraParticleSimulation(device, 64, 1);
  void createTerraParticleEmitterSimulation(device, 64, 1, packageEmitterConfig, 32);
  void createTerraParticleCompactor(device, stateBuffer, 64);
  void validateTerraParticleConfig(64, 1, limits);
  void validateTerraParticleStep(0.016, 4, 64);
  void validateTerraParticleCompactionCapacity(64, compactionLimits);
}
function compileParticleConsumerTypes(simulation: TerraParticleEmitterSimulation, compactor: TerraParticleCompactor): void {
  simulation.step(0, 0);
  compactor.compact();
}
void sampleTerraParticleSpawn(packageEmitterConfig, 6);
void validateTerraParticleEmitterConfig(packageEmitterConfig);
void node; void deviceOptions; void compileGpuApi; void compileExperimentalGpuApi; void compileTemporalHistoryApi;
void compileParticleGpuApi; void compileParticleConsumerTypes; void packageEmitterSample; void compileImportedLightGpuApi;
void TerraParticleError; void TerraParticleCompactionError; void TerraParticleEmitterConfigError;
void mesh; void parsed; void ssaoOptions; void ssaoInput; void patch; void triangle;
async function compileTwoDynamicPatchGiExample(canvas: HTMLCanvasElement, glb: ArrayBuffer, frame: TerraStaticGlbRendererFrame): Promise<void> {
  const example = await createTwoDynamicPatchGiLightExample(canvas, glb);
  try {
    await example.renderFrame(frame, { point: [2, 3, 2], spot: [-2, 4, 1] });
    await example.renderFrame(frame, { point: [1, 3, 2], spot: [0, 4, 1] });
  } finally {
    await example.dispose();
  }
}
void compileTwoDynamicPatchGiExample;
