import {
  createGltfGpuMorphSkinPntPoseValidator,
  validateGltfGpuMorphSkinPntPose,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { buildMorphSkinPntGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-fixture.ts';

const vertexCount = 30_000;
const prepared = prepareGltfGpuMorphSkinPntGlb(
  buildMorphSkinPntGlb(),
  { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 },
);
const positions = new Float32Array(vertexCount * 3);
const normals = new Float32Array(vertexCount * 3);
const tangents = new Float32Array(vertexCount * 4);
const jointIndices0 = new Uint32Array(vertexCount * 4);
const weights0 = new Float32Array(vertexCount * 4);
for (let vertex = 0; vertex < vertexCount; vertex += 1) {
  normals[vertex * 3 + 2] = 1;
  tangents[vertex * 4] = 1;
  tangents[vertex * 4 + 3] = 1;
  weights0[vertex * 4] = 1;
}
const largePrepared = {
  ...prepared,
  source: {
    ...prepared.source,
    positions,
    normals,
    tangents,
    jointIndices0,
    weights0,
  },
};
const weights = new Float32Array([0, 0]);
const matrices = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)]!;
}
function sampleBatches(run: () => void, warmupBatches: number, batches: number, posesPerBatch: number): number[] {
  for (let batch = 0; batch < warmupBatches; batch += 1) {
    for (let pose = 0; pose < posesPerBatch; pose += 1) run();
  }
  const timings: number[] = [];
  for (let batch = 0; batch < batches; batch += 1) {
    const start = performance.now();
    for (let pose = 0; pose < posesPerBatch; pose += 1) run();
    timings.push((performance.now() - start) / posesPerBatch);
  }
  return timings;
}

const warmupBatches = 3;
const sampleBatchesCount = 12;
const posesPerBatch = 5;
const fresh = sampleBatches(
  () => { validateGltfGpuMorphSkinPntPose(largePrepared, weights, matrices); },
  warmupBatches, sampleBatchesCount, posesPerBatch,
);
const cachedValidator = createGltfGpuMorphSkinPntPoseValidator(largePrepared);
const uniqueInfluenceSignatures = cachedValidator.influenceSignatureCount;
const cached = sampleBatches(
  () => { cachedValidator.validate(weights, matrices); },
  warmupBatches, sampleBatchesCount, posesPerBatch,
);
cachedValidator.dispose();
console.log(JSON.stringify({
  benchmark: 'morph-skin pose validation CPU only',
  vertices: vertexCount,
  uniqueInfluenceSignatures,
  warmupBatches,
  sampleBatches: sampleBatchesCount,
  posesPerBatch,
  comparedPaths: {
    freshValidatorEachPose: { medianMs: median(fresh), p95Ms: [...fresh].sort((a, b) => a - b)[Math.ceil(fresh.length * 0.95) - 1]! },
    persistentValidatedInfluenceSnapshot: { medianMs: median(cached), p95Ms: [...cached].sort((a, b) => a - b)[Math.ceil(cached.length * 0.95) - 1]! },
  },
  caveat: 'Node CPU microbenchmark only; no WebGPU, raster, or viewer timing.',
}, null, 2));
