import test from 'node:test';
import assert from 'node:assert/strict';
import {exactWorldGiTranslationAxisMiss as miss} from './support/terra/world-gi-axis-separation-oracle.ts';
const f=(xs:number[])=>xs.map(Math.fround);
test('two real translated Sponza reason-6 cases have exact zero-axis separation',()=>{
 const direction=[0,1,0];
 assert.equal(miss(f([-2.7217769623,3.385308981,-3.3376858234]),direction,f([1.44625366,13.4524632,.0494467169]),
  f([-9.034539222717285,2.1645092964172363,2.9315097332000732]),f([-9.034543991088867,2.1645092964172363,5.644186973571777]),
  f([-9.034543991088867,-2.172184944152832,5.644185543060303])),true);
 assert.equal(miss(f([.3916104734,3.9450016022,2.4851133823]),direction,f([.1390631,7.85508871,.114630125]),
  f([-.0007263183360919356,-2.4565844535827637,-3.5475590229034424]),f([-.000725707970559597,-1.9709930419921875,-3.5475590229034424]),
  f([2.1569316387176514,-1.9719843864440918,-3.5475594997406006])),true);
});
test('boundary, coplanar, nonzero near-parallel and translated hits remain unresolved',()=>{
 const p0=[0,0,0],p1=[1,0,0],p2=[0,1,0],t=[10,0,0];
 assert.equal(miss([10,.25,1],[0,0,-1],t,p0,p1,p2),false); // vertex-boundary hit
 assert.equal(miss([10.25,.25,0],[1,0,0],t,p0,p1,p2),false); // coplanar
 assert.equal(miss([9,.25,1],[Math.fround(1e-9),0,-1],t,p0,p1,p2),false); // near-parallel, unresolved
 assert.equal(miss([10.25,.25,1],[0,0,-1],t,p0,p1,p2),false); // interior hit
 assert.throws(()=>miss([.1,0,0],[0,1,0],t,p0,p1,p2),/finite f32/);
});
