import test from 'node:test';
import assert from 'node:assert/strict';
import {snapshotScreenDiffuseFrame} from '../src/terra/gi/screen/screen-diffuse-frame.ts';
const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
test('screen camera snapshots matching rigid view and inverse matrices',()=>{
 const view=id(),inverseView=id(),projection=id(),inverseProjection=id(),viewProjection=id();
 view[12]=-2;inverseView[12]=2;viewProjection[12]=-2;
 const frame={width:128,height:64,view,inverseView,projection,inverseProjection,viewProjection};
 const snapshot=snapshotScreenDiffuseFrame(frame);view[12]=99;
 assert.equal(snapshot.view[12],-2);
 assert.throws(()=>snapshotScreenDiffuseFrame(frame),/disagree/);
 const scaled=id(),inverseScaled=id();scaled[0]=2;inverseScaled[0]=.5;
 assert.throws(()=>snapshotScreenDiffuseFrame({...frame,view:scaled,inverseView:inverseScaled,viewProjection:scaled}),/rigid/);
 assert.throws(()=>snapshotScreenDiffuseFrame({...frame,width:999999}),/viewport/);
});
