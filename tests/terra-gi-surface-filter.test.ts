import assert from 'node:assert/strict';
import test from 'node:test';
import { SurfaceIrradianceFilter } from '../src/terra/gi/filter-surface-irradiance.ts';
import type { SurfaceSample, Vec3 } from '../src/terra/gi/types.ts';

const empty = new Float32Array(27);
function sample(position: Vec3, geometricNormal: Vec3 = [0,1,0], domainId = 0): SurfaceSample {
  return {position, geometricNormal, domainId, uv:[0,0], supportRadius:1,
    coefficients:empty, gradientU:empty, gradientV:empty, sampleCount:256};
}

test('GI filter reduces a signed coefficient spike on the same surface without crossing a corner or an unconnected face', () => {
  const filter = new SurfaceIrradianceFilter();
  const samples = [sample([0,0,0]),sample([.6,0,0]),sample([0,0,.6]),
    sample([0,.05,0],[1,0,0]),sample([0,.04,0]),sample([.05,0,0],[0,1,0],1)];
  filter.addTriangles(Uint32Array.of(0,1,2,0,1,3,0,1,5),Uint32Array.of(0,1,2,3,4,5));
  const input = new Float32Array(27*samples.length);
  for(let i=0;i<samples.length;i++) input[i*27] = .5;
  input[1] = -4;
  input[3*27+1] = 2;
  input[4*27+1] = 3;
  input[5*27+1] = 5;
  const output = filter.apply(samples,input);
  assert.ok(output[1]! > -4 && output[1]! < 0);
  assert.ok(output[28]! < 0 && output[55]! < 0);
  assert.equal(output[3*27+1],2);
  assert.equal(output[4*27+1],3);
  assert.equal(output[5*27+1],5);
  for(let i=0;i<samples.length;i++) assert.ok(Math.abs(output[i*27]!-.5) < 1e-6);
  assert.equal(input[1],-4);
});
