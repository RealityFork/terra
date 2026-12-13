import test from 'node:test';
import assert from 'node:assert/strict';
import { fitTerraStaticDirectionalShadow } from '../src/terra/renderer/static/static-renderer-shadow-casters.ts';

test('self-shadow diagnostic point and fixed light fit are inside the sampled map', () => {
  const size=64, px=48, py=32;
  const point=[(2*(px+0.5)/size-1)*1.5,(1-2*(py+0.5)/size)*1.5,0,1];
  const matrix=fitTerraStaticDirectionalShadow([0,0,0],3.6742346141747673,[1.6,0,1]);
  const clip=Array.from({length:4},(_,row)=>point.reduce((sum,value,column)=>sum+value*matrix[column*4+row]!,0));
  const u=clip[0]!/clip[3]!*.5+.5, v=.5-clip[1]!/clip[3]!*.5, z=clip[2]!/clip[3]!;
  assert.ok(u>1/512&&u<1-1/512&&v>1/512&&v<1-1/512&&z>0&&z<1);
  assert.ok(point[0]!>0.5&&point[0]!<1.5&&Math.abs(point[1]!)<0.1);
});
