import assert from 'node:assert/strict';
import test from 'node:test';
import { directDiffuseContribution, runPunctualMultilightInvariants, sumEnabledDirectDiffuse } from './terra-punctual-multilight-reference.ts';
import type { PunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';

test('disabled point source contributes zero and does not change an enabled spot', () => {
  const point:PunctualLighting={type:'point',color:[1,1,1],intensity:3,position:[0,0,2]};
  const spot:PunctualLighting={type:'spot',color:[1,0.5,0.25],intensity:2,position:[2,0,2],emissionDirection:[-1,0,-1],innerConeAngle:0.1,outerConeAngle:0.7};
  const pos=[0,0,0] as const, normal=[0,0,1] as const;
  assert.deepEqual(directDiffuseContribution(point,pos,normal,false),[0,0,0]);
  const expected=directDiffuseContribution(spot,pos,normal);
  assert.deepEqual(sumEnabledDirectDiffuse([{light:point,enabled:false},{light:spot,enabled:true}],pos,normal),expected);
});

test('enabled source contributions add linearly and increase with intensity', () => {
  const light:PunctualLighting={type:'point',color:[0.8,0.5,0.25],intensity:2,position:[0,0,2]};
  const point=[0,0,0] as const, normal=[0,0,1] as const;
  const base=directDiffuseContribution(light,point,normal);
  const doubled=directDiffuseContribution({...light,intensity:4},point,normal);
  assert.deepEqual(doubled,base.map((value)=>value*2));
  const total=sumEnabledDirectDiffuse([{light,enabled:true},{light,enabled:true}],point,normal);
  assert.deepEqual(total,base.map((value)=>value*2));
});

test('built-in multi-light invariants pass', () => {
  assert.match(runPunctualMultilightInvariants(),/^PASS/);
});
