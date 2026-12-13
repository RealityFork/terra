import test from 'node:test';
import assert from 'node:assert/strict';
import {exactWorldGiAffineAxisMiss as miss} from './support/terra/world-gi-affine-axis-oracle.ts';
const f=(a:number[])=>a.map(Math.fround), q=1.7484555314695172e-7;
const matrix=(x:number,y:number,z:number)=>f([1,0,-q,0,0,1,0,0,q,0,1,0,x,y,z,1]);
test('three observed Sponza rotated world rays strictly miss their actual affine triangle bounds',()=>{
 const cases=[
  {o:[8.1571559906,4.5949611664,-2.6618273258],t:[10.2044144,16.7034664,.144668877],p:[[-.0222230516374,.5033732653,-2.8609619141],[-.0222231280059,.487942338,-2.8763928413],[-.0222232807428,-.1561369598,-2.8763928413]]},
  {o:[-11.0329151154,3.0515027046,-1.88342154],t:[-11.9657249,16.884779,.01802246],p:[[1.5806063414,.8254457116,.129838869],[1.5151299238,.5879004002,.0643624887],[1.6979039907,.4871416986,.2471365333]]},
  {o:[8.8762369156,8.4483041763,2.5327577591],t:[10.2044144,16.7034664,.144668877],p:[[.3955149055,-.0769377127,2.4318842888],[.3955150545,.0652135462,2.4318842888],[-2.2220990658,-.6989632845,2.4318830967]]},
 ];
 for(const c of cases)assert.equal(miss(f(c.o),[0,1,0],matrix(...c.t as [number,number,number]),f(c.p[0]!),f(c.p[1]!),f(c.p[2]!)),true);
});
test('identity hits, boundary and nonzero direction remain unresolved',()=>{
 const m=matrix(0,0,0),p0=[0,0,0],p1=[1,0,0],p2=[0,1,0];
 assert.equal(miss([0,0,1],[0,0,-1],m,p0,p1,p2),false);
 assert.equal(miss([.5,.5,1],[Math.fround(1e-9),0,-1],m,p0,p1,p2),false);
 assert.throws(()=>miss([.1,0,0],[0,1,0],m,p0,p1,p2),/finite f32/);
});
