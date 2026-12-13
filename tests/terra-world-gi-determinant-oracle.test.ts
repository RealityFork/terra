import test from 'node:test';
import assert from 'node:assert/strict';
import {exactWorldGiDeterminantSign as sign} from './support/terra/world-gi-determinant-oracle.ts';

test('exact dyadic determinant distinguishes parallel and winding',()=>{
 const p0=[0,0,0],p1=[1,0,0],p2=[0,1,0];
 assert.equal(sign(p0,p1,p2,[0,0,1]),-1);
 assert.equal(sign(p0,p2,p1,[0,0,1]),1);
 assert.equal(sign(p0,p1,p2,[1,0,0]),0);
 assert.throws(()=>sign(p0,p1,p2,[.1,0,1]),/f32/);
});
test('rounded zero can conceal a nonzero exact determinant',()=>{
 const a=-0.5224383473396301,b=0.82698655128479,c=0.2249833345413208,d=0.14213038980960846;
 const f=Math.fround,rounded=f(f(a*c)+f(b*d));
 assert.equal(rounded,0);
 assert.notEqual(a*c+b*d,0);
 // ray=(0,0,1), p2=(d,-c,0), so cross(ray,p2)=(c,d,0).
 assert.equal(sign([0,0,0],[a,b,0],[d,-c,0],[0,0,1]),-1);
});
