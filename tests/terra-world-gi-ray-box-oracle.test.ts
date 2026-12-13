import test from 'node:test';
import assert from 'node:assert/strict';
import {exactWorldGiTranslationRayBoxMiss as miss} from './support/terra/world-gi-ray-box-oracle.ts';
const f=(a:number[])=>a.map(Math.fround),near=Math.fround(.001),far=Math.fround(10000);
test('real Sponza range292 triangle12993 ray misses its exact translated AABB',()=>{
 const p0=f([.09977355599403381,1.767547845840454,1.247198462486267]);
 const p1=f([.099761962890625,1.7548965215682983,1.2471190690994263]);
 const p2=f([.09978515654802322,1.7679470777511597,1.2472021579742432]);
 assert.equal(miss(f([5.76689005,5.58360338,-6.20488644]),f([.30378243,.95273924,-.00203522]),
  f([6.16054058,5.432582,-7.45278358]),p0,p1,p2,near,far),true);
});
test('hits, grazing, coplanar, signed directions and tiny values are not false misses',()=>{
 const p0=[0,0,0],p1=[1,0,0],p2=[0,1,0],t=[10,0,0];
 assert.equal(miss([10.25,.25,1],[0,0,-1],t,p0,p1,p2,0,10),false);
 assert.equal(miss([10,0,1],[0,0,-1],t,p0,p1,p2,0,10),false);
 assert.equal(miss([10.5,.5,0],[1,0,0],t,p0,p1,p2,0,10),false);
 assert.equal(miss([12,.5,0],[-1,0,0],t,p0,p1,p2,0,10),false);
 assert.equal(miss([12,2,1],[-1,0,-1],t,p0,p1,p2,0,10),true);
 const tiny=Math.fround(2**-149);
 assert.equal(miss([10.5,.5,0],[tiny,0,0],t,p0,p1,p2,0,10),false);
 assert.throws(()=>miss([.1,0,0],[0,1,0],t,p0,p1,p2,0,10),/f32/);
});
