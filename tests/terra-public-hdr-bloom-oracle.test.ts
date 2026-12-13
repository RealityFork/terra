import test from 'node:test';
import assert from 'node:assert/strict';
import { terraTextureBloomCpu } from '../src/terra/postprocess/bloom-texture.ts';

test('analytic marker placement creates a local halo and leaves the far ROI unchanged',()=>{
  const width=128,height=128,source=new Float32Array(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const nx=((x+.5)/64-1)/.09,ny=(1-(y+.5)/64)/.09;
    const marker=ny>=-.7&&ny<=.8&&Math.abs(nx)<=.8*(.8-ny)/1.5;
    const p=(y*width+x)*4;source.set(marker?[4,1,.5,1]:[.03,.03,.03,1],p);
  }
  const {composite}=terraTextureBloomCpu(source,width,height,{threshold:1,knee:0,radius:8,intensity:1});
  const encode=(x:number)=>{const t=x/(1+x);return 255*(t<=.0031308?12.92*t:1.055*t**(1/2.4)-.055);};
  let halo=0,far=0;
  for(let y=60;y<69;y++)for(let x=69;x<79;x++){const p=(y*width+x)*4;if(encode(composite[p]!)-encode(source[p]!)>3)halo++;}
  for(let y=55;y<73;y++)for(let x=10;x<25;x++){const p=(y*width+x)*4;if(Math.abs(composite[p]!-source[p]!)>1e-7)far++;}
  assert.ok(halo>=4,'expected halo ROI to contain visible response; got '+halo);
  assert.equal(far,0);
});
