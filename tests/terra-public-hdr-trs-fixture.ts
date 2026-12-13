import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

export function hdrTrsCamera() {
  const focal = 1 / Math.tan(.5);
  const view = new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,-4,1]);
  const projection = new Float32Array([focal,0,0,0,0,focal,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]);
  const viewProjectionMatrix = new Float32Array([focal,0,0,0,0,focal,0,0,0,0,-1.001001,-1,0,0,3.9039039,4]);
  return { view, projection, viewProjectionMatrix };
}

/** A single static triangle translated +0.45 along x over one second. */
export function hdrTrsFixture(): Uint8Array {
  const source = parseGLB(buildStaticRendererGlb({baseColor:[1,1,1,1]}));
  if(!source.bin) throw new Error('Missing geometry');
  const doc = structuredClone(source.json) as Record<string, any>;
  doc.scenes=[{nodes:[0]}]; doc.nodes=[{mesh:0}];
  const base=new Uint8Array(source.bin), offset=(base.length+3)&~3;
  const bin=new Uint8Array(offset+32); bin.set(base);
  bin.set(new Uint8Array(new Float32Array([0,1,0,0,0,.45,0,0]).buffer),offset);
  const timeView=doc.bufferViews.length, moveView=timeView+1, timeAccessor=doc.accessors.length, moveAccessor=timeAccessor+1;
  doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:8},{buffer:0,byteOffset:offset+8,byteLength:24});
  doc.accessors.push({bufferView:timeView,componentType:5126,count:2,type:'SCALAR',min:[0],max:[1]},
    {bufferView:moveView,componentType:5126,count:2,type:'VEC3'});
  doc.animations=[{samplers:[{input:timeAccessor,output:moveAccessor,interpolation:'LINEAR'}],
    channels:[{sampler:0,target:{node:0,path:'translation'}}]}];
  doc.buffers[0].byteLength=bin.length;
  const json=new TextEncoder().encode(JSON.stringify(doc)), padded=(json.length+3)&~3;
  const out=new Uint8Array(28+padded+bin.length),view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,bin.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);
  return out;
}
