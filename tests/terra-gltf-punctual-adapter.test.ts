import assert from 'node:assert/strict';
import test from 'node:test';
import { adaptGltfPunctualLights, GltfPunctualLightAdapterError } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { evaluatePunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';

const extension = 'KHR_lights_punctual';
function matrix(x=0,y=0,z=0): number[] {
  return [1,0,0,0, 0,1,0,0, 0,0,1,0, x,y,z,1];
}
const doc = {
  extensionsUsed: [extension],
  extensions: { [extension]: { lights: [
    { type: 'directional', color: [1, 0.5, 0.25], intensity: 2 },
    { type: 'point', color: [0.4, 0.6, 0.8], intensity: 3, range: 5 },
    { type: 'spot', color: [0.2, 0.4, 0.6], intensity: 4, range: 7, spot: { innerConeAngle: 0.2, outerConeAngle: 0.6 } },
  ] } },
  nodes: [
    { extensions: { [extension]: { light: 0 } } },
    { extensions: { [extension]: { light: 1 } } },
    { extensions: { [extension]: { light: 2 } } },
  ],
};

test('adapts each node binding to evaluator inputs with world transform and source photometry', () => {
  const spotRotation = [0,0,-1,0, 0,1,0,0, 1,0,0,0, -2,1,0,1];
  const lights = adaptGltfPunctualLights(doc, [matrix(8,9,10), matrix(2,3,4), spotRotation]);
  assert.equal(lights.length, 3);
  assert.deepEqual(lights[0], {
    type: 'directional', color: [1,0.5,0.25], intensity: 2, emissionDirection: [0,0,-1],
  });
  assert.deepEqual(lights[1], {
    type: 'point', color: [0.4,0.6,0.8], intensity: 3, position: [2,3,4], range: 5,
  });
  assert.deepEqual(lights[2], {
    type: 'spot', color: [0.2,0.4,0.6], intensity: 4, position: [-2,1,0],
    emissionDirection: [-1,0,0], range: 7, innerConeAngle: 0.2, outerConeAngle: 0.6,
  });
  const point = evaluatePunctualLighting(lights[1]!, [2,3,2]);
  assert.ok(Math.abs(point.attenuation - (1 - 0.4 ** 4) / 4) < 1e-12);
  const spot = evaluatePunctualLighting(lights[2]!, [-3,1,0]);
  const spotRangeEnvelope = 1 - (1 / 7) ** 4;
  assert.ok(Math.abs(spot.attenuation - spotRangeEnvelope) < 1e-12);
  assert.ok(Math.abs(spot.incidentRgb[0] - 0.8 * spotRangeEnvelope) < 1e-12);
  assert.ok(Math.abs(spot.incidentRgb[1] - 1.6 * spotRangeEnvelope) < 1e-12);
  assert.ok(Math.abs(spot.incidentRgb[2] - 2.4 * spotRangeEnvelope) < 1e-12);
});

test('accepts node-index maps and returns no instances when extension is absent', () => {
  const map = new Map<number, ArrayLike<number>>([[0,matrix()], [1,matrix(1,2,3)], [2,matrix()]]);
  assert.equal(adaptGltfPunctualLights(doc,map).length,3);
  assert.deepEqual(adaptGltfPunctualLights({},[]),[]);
});

test('refuses missing matrices, sheared matrices and required unsupported extensions', () => {
  assert.throws(() => adaptGltfPunctualLights(doc,[matrix()]), /Missing precomputed world matrix for light node 1/);
  const shear = matrix(); shear[4] = 0.5;
  assert.throws(() => adaptGltfPunctualLights(doc,[matrix(),matrix(),shear]), /contains shear/);
  const unsupported = {
    ...doc,
    extensionsUsed: [extension,'EXT_unknown'],
    extensionsRequired: ['EXT_unknown'],
  };
  assert.throws(() => adaptGltfPunctualLights(unsupported,[matrix(),matrix(),matrix()]), /required extensions are unsupported/);
});

test('point lights only need affine finite translation and get independent color tuples', () => {
  const pointDoc = {
    extensionsUsed: [extension],
    extensions: { [extension]: { lights: [{ type: 'point', color: [0.2,0.3,0.4], intensity: 2 }] } },
    nodes: [
      { extensions: { [extension]: { light: 0 } } },
      { extensions: { [extension]: { light: 0 } } },
    ],
  };
  const collapsedZ = [1,0,0,0, 0,1,0,0, 0,0,0,0, 4,5,6,1];
  const skewedAndCollapsedZ = [1,0.25,0,0, 0,1,0,0, 0,0,0,0, 7,8,9,1];
  const lights = adaptGltfPunctualLights(pointDoc,[collapsedZ,skewedAndCollapsedZ]);
  assert.deepEqual(lights.map((light)=>light.type==='point'?light.position:null),[[4,5,6],[7,8,9]]);
  assert.notEqual(lights[0]!.color,lights[1]!.color);
  (lights[0]!.color as unknown as number[])[0]=0.9;
  assert.equal(lights[1]!.color[0],0.2);
  const nonAffine=[...collapsedZ]; nonAffine[15]=2;
  assert.throws(()=>adaptGltfPunctualLights(pointDoc,[nonAffine,collapsedZ]),/must be affine/);
  const nonFinite=[...collapsedZ]; nonFinite[12]=Number.NaN;
  assert.throws(()=>adaptGltfPunctualLights(pointDoc,[nonFinite,collapsedZ]),/must be finite/);
});

test('rejects transforms and parsed values outside the evaluator contract', () => {
  const collapsedZ = matrix(); collapsedZ[8]=0; collapsedZ[9]=0; collapsedZ[10]=0;
  assert.throws(() => adaptGltfPunctualLights(doc,[collapsedZ,matrix(),matrix()]), GltfPunctualLightAdapterError);
  const unsafeIntensity = {
    ...doc,
    extensions: { [extension]: { lights: [
      { type:'point', intensity:1e25 },
    ] } },
    nodes: [{ extensions: { [extension]: { light:0 } } }],
  };
  assert.throws(() => adaptGltfPunctualLights(unsafeIntensity,[matrix()]), /CPU evaluator's supported numeric range/);
});
