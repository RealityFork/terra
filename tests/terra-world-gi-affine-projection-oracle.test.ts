import test from 'node:test';
import assert from 'node:assert/strict';
import {exactWorldGiAffineProjectedMiss as miss} from './support/terra/world-gi-affine-projection-oracle.ts';
const f=(v:number[])=>v.map(Math.fround),model=(x:number,y:number,z:number)=>f([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);
test('two actual Sponza shadows lie outside their exact XZ triangle projection',()=>{
 assert.equal(miss(f([-9.619949340820312,7.81549072265625,-6.161087512969971]),[0,1,0],model(-9.63487,5.4509306,-7.46849775),
  f([.01165771484375,3.475278854370117,1.312526822090149]),f([.01165771484375,3.329188108444214,1.3125280141830444]),
  f([.015045166015625,3.32501220703125,1.3045605421066284])),true);
 assert.equal(miss(f([-8.150900840759277,6.881380558013916,-3.4479894638061523]),[0,1,0],model(-8.069544,6.10853767,-2.99211359),
  f([-.44597747921943665,2.136399269104004,-.4529699683189392]),f([.44490018486976624,2.136399507522583,-.4576275646686554]),
  f([.44490018486976624,1.654929757118225,-.4576275646686554])),true);
});
test('projected interior, edges, vertices and non-axis rays remain unresolved',()=>{
 const m=model(0,0,0),p0=[0,0,0],p1=[1,0,0],p2=[0,0,1],ray=[0,1,0];
 assert.equal(miss([.25,0,.25],ray,m,p0,p1,p2),false);
 assert.equal(miss([.5,0,.5],ray,m,p0,p1,p2),false);
 assert.equal(miss([0,0,0],ray,m,p0,p1,p2),false);
 assert.equal(miss([2,0,2],ray,m,p0,p1,p2),true);
 assert.equal(miss([2,0,2],[Math.fround(1e-9),1,0],m,p0,p1,p2),false);
});
