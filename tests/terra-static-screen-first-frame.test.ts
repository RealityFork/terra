import test from 'node:test';
import assert from 'node:assert/strict';
import {encodeStaticScreenFirstFrame,submitStaticScreenFirstFrame} from '../src/terra/renderer/static/static-renderer-screen-first-frame.ts';
test('source, visibility and bounce share ordered encoder and roll back together',()=>{
 const calls:string[]=[],revision={},encoder={};
 const token=(label:string)=>({submitted(){calls.push(label+' submitted');},cancel(){calls.push(label+' cancel');}});
 const part=(label:string)=>({encode(e:unknown){assert.equal(e,encoder);calls.push(label);return token(label);}});
 const source=part('source'),visibility=part('visibility'),bounce=part('bounce');
 const input:any={encoder,attachments:{revision},revision,frame:{},admission:{sceneRevision:revision,sourceRevision:revision,bvhRevision:revision},
  direction:[0,1,0],irradiance:[1,1,1],draws:[],packet:new Float32Array(),trace:{},source,visibility,bounce};
 const tx=encodeStaticScreenFirstFrame(input);
 assert.deepEqual(calls,['source','visibility','bounce']);tx.submitted();
 assert.deepEqual(calls.slice(3),['source submitted','visibility submitted','bounce submitted']);
 calls.length=0;input.bounce={encode(){throw Error('failure');}};
 assert.throws(()=>encodeStaticScreenFirstFrame(input),/failure/);
 assert.deepEqual(calls,['source','visibility','source cancel','visibility cancel']);
 calls.length=0;input.admission.bvhRevision={};
 assert.throws(()=>encodeStaticScreenFirstFrame(input),/revision/);assert.deepEqual(calls,[]);
});
test('submit drops encoded frame when scene becomes stale before submission',()=>{
 const calls:string[]=[],revision={},attachments={revision};let current=true;
 const token=(label:string)=>({submitted(){calls.push(label+' submitted');},cancel(){calls.push(label+' cancel');}});
 const owner=(label:string)=>({encode(){calls.push(label);return token(label);}});
 const input:any={attachments,revision,frame:{},admission:{sceneRevision:revision,sourceRevision:revision,bvhRevision:revision},
  direction:[0,1,0],irradiance:[1,1,1],draws:[],packet:new Float32Array(),trace:{},source:owner('source'),visibility:owner('visibility'),bounce:owner('bounce')};
 const device:any={createCommandEncoder:()=>({finish:()=>({})}),queue:{submit(){calls.push('submit');}}};
 const attachmentOwner:any={get:()=>attachments,begin:()=>token('attachment')};
 assert.throws(()=>submitStaticScreenFirstFrame(device,input,{attachmentOwner,isCurrent:()=>current,recordRaster(){current=false;}}),/stale/);
 assert.deepEqual(calls,['source','visibility','bounce','source cancel','visibility cancel','bounce cancel','attachment cancel']);
 calls.length=0;current=true;submitStaticScreenFirstFrame(device,input,{attachmentOwner,isCurrent:()=>current,recordRaster(){}});
 assert.deepEqual(calls,['source','visibility','bounce','submit','source submitted','visibility submitted','bounce submitted','attachment submitted']);
});
