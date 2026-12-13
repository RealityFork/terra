import assert from 'node:assert/strict';
import test from 'node:test';
import {
  evaluateGltfPunctualPbrDirectSum,
  TerraGltfPunctualPbrError,
  TERRA_GLTF_PUNCTUAL_PBR_MAX_LIGHTS,
} from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import type { PunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';

const material={baseColor:[0.8,0.45,0.2] as const,metallic:0,roughness:0.55};
const point:PunctualLighting={type:'point',position:[0,1,0],range:8,color:[1,0.8,0.6],intensity:5};
const directional:PunctualLighting={type:'directional',emissionDirection:[0,-1,0],color:[0.7,0.8,1],intensity:2};

test('returns zero for no direct lights and for a fully back-facing surface',()=>{
  assert.deepEqual(evaluateGltfPunctualPbrDirectSum([], [0,0,0],[0,1,0],[0,1,1],material),[0,0,0]);
  assert.deepEqual(evaluateGltfPunctualPbrDirectSum([point],[0,0,0],[0,-1,0],[0,1,1],material),[0,0,0]);
});

test('uses metallic-roughness energy split: conductor loses diffuse, retains specular',()=>{
  const conductor=evaluateGltfPunctualPbrDirectSum([point],[0,0,0],[0,1,0],[0,1,1],{
    baseColor:[0.8,0.45,0.2],metallic:1,roughness:0.35,
  });
  const blackConductor=evaluateGltfPunctualPbrDirectSum([point],[0,0,0],[0,1,0],[0,1,0],{
    baseColor:[0,0,0],metallic:1,roughness:0.35,
  });
  assert.ok(conductor.some(channel=>channel>0));
  assert.deepEqual(blackConductor,[0,0,0]);
});

test('point attenuation decreases with distance while directional direct light is position-independent',()=>{
  const near=evaluateGltfPunctualPbrDirectSum([{...point,range:undefined}], [0,0,0],[0,1,0],[0,1,1],material);
  const far=evaluateGltfPunctualPbrDirectSum([{...point,range:undefined}], [0,-1,0],[0,1,0],[0,1,1],material);
  assert.ok(near[0]>far[0]);
  const d0=evaluateGltfPunctualPbrDirectSum([directional],[0,0,0],[0,1,0],[0,1,1],material);
  const d1=evaluateGltfPunctualPbrDirectSum([directional],[1e4,-3e3,9],[0,1,0],[0,1,1],material);
  for(let i=0;i<3;i++) assert.ok(Math.abs(d0[i]-d1[i])<1e-6);
});

test('rejects malformed material values and more than the bounded light count',()=>{
  assert.throws(()=>evaluateGltfPunctualPbrDirectSum([point],[0,0,0],[0,1,0],[0,1,1],{
    baseColor:[1,0,0],metallic:1.01,roughness:0.5,
  }),TerraGltfPunctualPbrError);
  assert.throws(()=>evaluateGltfPunctualPbrDirectSum(
    new Array(TERRA_GLTF_PUNCTUAL_PBR_MAX_LIGHTS+1).fill(directional),
    [0,0,0],[0,1,0],[0,1,1],material,
  ),/bounded maximum/);
});

test('range and spot cutoff remain part of each summed light contribution',()=>{
  const spot:PunctualLighting={type:'spot',position:[0,3,0],emissionDirection:[0,-1,0],
    color:[1,1,1],intensity:10,range:5,innerConeAngle:0.1,outerConeAngle:0.5};
  const inside=evaluateGltfPunctualPbrDirectSum([spot],[0,0,0],[0,1,0],[0,1,1],material);
  const outside=evaluateGltfPunctualPbrDirectSum([spot],[3,0,0],[0,1,0],[0,1,1],material);
  const beyondRange=evaluateGltfPunctualPbrDirectSum([spot],[0,-3,0],[0,1,0],[0,1,1],material);
  assert.ok(inside.some(value=>value>0));
  assert.deepEqual(outside,[0,0,0]);
  assert.deepEqual(beyondRange,[0,0,0]);
});
