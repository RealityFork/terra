import test from 'node:test';
import assert from 'node:assert/strict';
import {traceScreenDiffuseRay} from '../src/terra/gi/screen/screen-diffuse-trace.ts';

test('perspective source depth sees the donor at the real receiver ray crossing',()=>{
 const width=256,height=256,eye=[3,0,.5],length=Math.hypot(3,.5),zx=3/length,zz=.5/length,f=1/Math.tan(Math.PI/6),near=.1,far=20,A=far/(near-far),B=near*far/(near-far);
 const projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,A,-1,0,0,B,0]);
 const inverseProjection=new Float32Array([1/f,0,0,0,0,1/f,0,0,0,0,0,1/B,0,0,-1,A/B]);
 const x=[zz,0,-zx],y=[0,1,0],z=[zx,0,zz],depth=new Float32Array(width*height).fill(1),normal=new Float32Array(width*height*4),radiance=new Float32Array(width*height*4);
 // Independent geometric raster oracle: cast through each pixel center, find
 // the nearest front-facing triangle plane, then project its real view depth.
 for(let py=0;py<height;py++)for(let px=0;px<width;px++){
  const dx=((px+.5)/width*2-1)/f,dy=(1-(py+.5)/height*2)/f;
  const ray=x.map((v,i)=>v*dx+y[i]!*dy-z[i]!);let best=Infinity,face=-1,hit:number[]=[];
  for(const plane of [0,1]){
   const dist=(plane-eye[2]!)/ray[2]!;if(dist<=0||dist>=best)continue;
   const p=eye.map((v,i)=>v+ray[i]!*dist),inside=plane===0?
    p[1]!>=-.7&&p[1]!<=1.4&&Math.abs(p[0]!)<=(1.4-p[1]!)/2.1:
    p[1]!>=-.85&&p[1]!<=-.05&&Math.abs(p[0]!)<=(-.05-p[1]!)*.5;
   if(inside){best=dist;face=plane;hit=p;}
  }
  if(face<0)continue;
  const viewZ=(hit[0]!-eye[0]!)*z[0]!+(hit[2]!-eye[2]!)*z[2]!;
  const i=py*width+px;depth[i]=(A*viewZ+B)/-viewZ;
  const sign=face===0?1:-1;normal.set([sign*-zx,0,sign*zz,1],i*4);radiance.set([1,1,1,1],i*4);
 }
 const origin:[number,number,number]=[-zx*.001,0,-length+zz*.001];
 const direction:[number,number,number]=[-zx*Math.sqrt(.75),-.5,zz*Math.sqrt(.75)];
 const result=traceScreenDiffuseRay({width,height,depth,normal,radiance,projection,inverseProjection,origin,direction,stepLength:.02,thickness:.08,maxSteps:64});
 assert.ok(normal[(128*width+128)*4]!<0,'center ROI must see +Z receiver');
 assert.equal(result.state,'hit',JSON.stringify(result));if(result.state==='hit'){
  assert.ok(normal[(result.pixel[1]*width+result.pixel[0])*4]!>0,'ray must hit −Z donor');
  assert.ok(result.pixel[0]>40&&result.pixel[0]<65&&result.pixel[1]>155&&result.pixel[1]<185,JSON.stringify(result));
 }
});
