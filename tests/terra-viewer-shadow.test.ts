import assert from 'node:assert/strict';
import test from 'node:test';
import { terraViewerShadowShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { getViewerShadowEligibility, makeViewerDirectionalShadowMatrix, packWorldShadowCasters } from '../src/terra/viewer/lighting/viewer-shadow.ts';

test('shadow receiver shader remaps PCF resources without colliding with viewer bindings', () => {
  assert.match(terraViewerShadowShader, /@group\(0\) @binding\(2\) var<uniform> shadowLight/);
  assert.match(terraViewerShadowShader, /@group\(3\) @binding\(0\) var terraShadowDepth/);
  assert.match(terraViewerShadowShader, /@group\(3\) @binding\(1\) var terraShadowCompare/);
  assert.match(terraViewerShadowShader, /terraDirectionalShadow\(shadowClip, 0\.001\)/);
  assert.match(terraViewerShadowShader, /if \(material\.alpha\.x < 0\.5\)/);
  const bindings = [...terraViewerShadowShader.matchAll(/@group\((\d+)\)\s*@binding\((\d+)\)/g)]
    .map((match) => `${match[1]}:${match[2]}`);
  assert.equal(new Set(bindings).size, bindings.length, 'every statically declared WGSL binding must be unique');
});

test('viewer shadow eligibility is restricted to static scenes with opaque casters', () => {
  assert.equal(getViewerShadowEligibility(false, 2), 'eligible');
  assert.equal(getViewerShadowEligibility(false, 0), 'no-opaque-casters');
  assert.equal(getViewerShadowEligibility(true, 2), 'animated');
  assert.throws(() => getViewerShadowEligibility(false, -1), /nonnegative safe integer/);
});

test('shadow caster preparation expands indexed triangles and applies instance world transform', () => {
  const source = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 99, 99, 99]);
  const world = new Float32Array([
    2, 0, 0, 0,
    0, 3, 0, 0,
    0, 0, 1, 0,
    5, -2, 4, 1,
  ]);
  const result = packWorldShadowCasters([{ positions: source, indices: new Uint32Array([0, 1, 2]), worldMatrix: world }]);
  assert.equal(result.length, 1);
  assert.equal(result[0]?.vertexCount, 3);
  assert.deepEqual([...result[0]!.positions], [5, -2, 4, 7, -2, 4, 5, 1, 4]);
});

test('shadow caster preparation handles multiple instances without mutating source geometry', () => {
  const positions = new Float32Array([1, 2, 3, 2, 2, 3, 1, 3, 3]);
  const before = positions.slice();
  const indices = new Uint32Array([0, 1, 2]);
  const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const translated = identity.slice(); translated[12] = -10;
  const result = packWorldShadowCasters([
    { positions, indices, worldMatrix: identity },
    { positions, indices, worldMatrix: translated },
  ]);
  assert.deepEqual([...result[0]!.positions], [...positions]);
  assert.deepEqual([...result[1]!.positions], [-9, 2, 3, -8, 2, 3, -9, 3, 3]);
  assert.deepEqual(positions, before);
});

test('shadow caster preparation rejects invalid triangles, indices, matrices and nonfinite transforms', () => {
  const positions = new Float32Array([0, 0, 0]);
  const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  assert.throws(() => packWorldShadowCasters([{ positions, indices: new Uint32Array([0]), worldMatrix: identity }]), /indexed triangles/);
  assert.throws(() => packWorldShadowCasters([{ positions, indices: new Uint32Array([0, 0, 1]), worldMatrix: identity }]), /index exceeds/);
  assert.throws(() => packWorldShadowCasters([{ positions, indices: new Uint32Array([0, 0, 0]), worldMatrix: new Float32Array(15) }]), /4x4/);
  const invalid = identity.slice(); invalid[0] = Infinity;
  assert.throws(() => packWorldShadowCasters([{ positions, indices: new Uint32Array([0, 0, 0]), worldMatrix: invalid }]), /not finite/);
});

test('viewer directional shadow matrix is finite and maps the target into the WebGPU clip volume', () => {
  const center: [number, number, number] = [2, -1, 3];
  const matrix = makeViewerDirectionalShadowMatrix(center, 4);
  assert.equal(matrix.length, 16);
  assert.ok([...matrix].every(Number.isFinite));
  const x = matrix[0]! * center[0] + matrix[4]! * center[1] + matrix[8]! * center[2] + matrix[12]!;
  const y = matrix[1]! * center[0] + matrix[5]! * center[1] + matrix[9]! * center[2] + matrix[13]!;
  const z = matrix[2]! * center[0] + matrix[6]! * center[1] + matrix[10]! * center[2] + matrix[14]!;
  const w = matrix[3]! * center[0] + matrix[7]! * center[1] + matrix[11]! * center[2] + matrix[15]!;
  assert.ok(Math.abs(x / w) < 1e-5);
  assert.ok(Math.abs(y / w) < 1e-5);
  assert.ok(z / w > 0 && z / w < 1);
  assert.throws(() => makeViewerDirectionalShadowMatrix(center, 0), /positive radius/);
});
