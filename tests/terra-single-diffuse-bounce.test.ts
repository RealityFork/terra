import assert from 'node:assert/strict';
import test from 'node:test';
import { estimateSingleDiffuseBounce, type BounceVisibility, type BounceSurfacePatch, type DiffuseSurfacePatch } from '../src/terra/gi/single-diffuse-bounce.ts';
import type { PunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';

const bounce:BounceSurfacePatch={center:[0,0,0],normal:[0,0,2],albedo:[0.8,0.5,0.2],area:1};
const receiver:DiffuseSurfacePatch={center:[0,0,2],normal:[0,0,-1],albedo:[0.3,0.3,0.3]};
const source=(position:readonly [number,number,number],intensity=4):PunctualLighting=>({
  type:'point',color:[1,1,1],intensity,position,
});
const visible:BounceVisibility=()=>true;

test('computes one Lambertian bounce with cosine, albedo over pi and geometric form factor',()=>{
  const result=estimateSingleDiffuseBounce(source([0,0,2]),bounce,receiver,visible);
  assert.deepEqual(result.directIrradianceAtBounceRgb,[1,1,1]);
  assert.ok(Math.abs(result.bounceRadianceRgb[0]-0.8/Math.PI)<1e-12);
  assert.ok(Math.abs(result.geometricFormFactor-1/(4*Math.PI))<1e-12);
  assert.ok(Math.abs(result.indirectIrradianceRgb[0]-0.8/(4*Math.PI))<1e-12);
  assert.equal(result.sourceVisible,true);
  assert.equal(result.patchVisible,true);
});

test('visibility callback can block either incoming direct segment or outgoing bounce segment',()=>{
  const calls:string[]=[];
  const blockIncoming:BounceVisibility=(segment)=>{calls.push(segment.kind);return segment.kind!=='source-to-bounce';};
  const incoming=estimateSingleDiffuseBounce(source([0,0,2]),bounce,receiver,blockIncoming);
  assert.deepEqual(incoming.indirectIrradianceRgb,[0,0,0]);
  assert.deepEqual(incoming.directIrradianceAtBounceRgb,[0,0,0]);
  assert.deepEqual(calls,['source-to-bounce']);

  const blockOutgoing:BounceVisibility=(segment)=>segment.kind!=='bounce-to-receiver';
  const outgoing=estimateSingleDiffuseBounce(source([0,0,2]),bounce,receiver,blockOutgoing);
  assert.ok(outgoing.bounceRadianceRgb[0]>0);
  assert.deepEqual(outgoing.indirectIrradianceRgb,[0,0,0]);
  assert.equal(outgoing.sourceVisible,true);
  assert.equal(outgoing.patchVisible,false);
});

test('returns zero for backfacing incoming or outgoing surfaces',()=>{
  const incomingBackface={...bounce,normal:[0,0,-1] as const};
  assert.deepEqual(estimateSingleDiffuseBounce(source([0,0,2]),incomingBackface,receiver,visible).indirectIrradianceRgb,[0,0,0]);
  const outgoingBackface={...receiver,normal:[0,0,1] as const};
  assert.deepEqual(estimateSingleDiffuseBounce(source([0,0,2]),bounce,outgoingBackface,visible).indirectIrradianceRgb,[0,0,0]);
});

test('inter-patch irradiance falls with inverse square distance',()=>{
  const near=estimateSingleDiffuseBounce(source([0,0,2]),bounce,receiver,visible);
  const farReceiver={...receiver,center:[0,0,4] as const};
  const far=estimateSingleDiffuseBounce(source([0,0,2]),bounce,farReceiver,visible);
  assert.ok(Math.abs(far.indirectIrradianceRgb[0]*4-near.indirectIrradianceRgb[0])<1e-12);
});

test('moving the direct point source changes the indirect bounce; zero direct source adds no ambient',()=>{
  const fixed=estimateSingleDiffuseBounce(source([0,0,2]),bounce,receiver,visible);
  const moved=estimateSingleDiffuseBounce(source([1,0,2]),bounce,receiver,visible);
  assert.ok(fixed.indirectIrradianceRgb[0]>moved.indirectIrradianceRgb[0]);
  const dark=estimateSingleDiffuseBounce(source([0,0,2],0),bounce,receiver,visible);
  assert.deepEqual(dark.indirectIrradianceRgb,[0,0,0]);
  assert.deepEqual(dark.directIrradianceAtBounceRgb,[0,0,0]);
});

test('bounds inputs and computed patch energy',()=>{
  assert.throws(()=>estimateSingleDiffuseBounce(source([0,0,2],1e13),bounce,receiver,visible),/intensity/);
  assert.throws(()=>estimateSingleDiffuseBounce(source([0,0,2]),{...bounce,area:1e7},receiver,visible),/area/);
  assert.throws(()=>estimateSingleDiffuseBounce(source([0,0,2]),bounce,{...receiver,albedo:[1.1,0,0]},visible),/albedo/);
  assert.throws(()=>estimateSingleDiffuseBounce(source([0,0,2]),bounce,{...receiver,center:[0,0,0]},visible),/at least/);
});
