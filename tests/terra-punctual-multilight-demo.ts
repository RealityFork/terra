import { PUNCTUAL_LIGHTING_WGSL, type PunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';
import { packSceneUniform } from './terra-punctual-lighting-demo-uniform.ts';
import { runPunctualMultilightInvariants } from './terra-punctual-multilight-reference.ts';

const canvas=document.querySelector<HTMLCanvasElement>('#surface')!;
const status=document.querySelector<HTMLDivElement>('#status')!;
const animateInput=document.querySelector<HTMLInputElement>('#animate')!;
const intensityInput=document.querySelector<HTMLInputElement>('#intensity')!;
const rangeInput=document.querySelector<HTMLInputElement>('#range')!;
const checkboxes=[0,1,2,3].map((index)=>document.querySelector<HTMLInputElement>(`#light${index}`)!);
const intensityOut=document.querySelector<HTMLOutputElement>('#intensityOut')!;
const rangeOut=document.querySelector<HTMLOutputElement>('#rangeOut')!;
let activeDevice:GPUDevice|undefined;
function statusText(message:string,error=false):void{status.textContent=message;status.style.color=error?'#ff9a9a':'#96dfb7';}
function updateLabels():void{intensityOut.value=`${Number(intensityInput.value).toFixed(2)}×`;rangeOut.value=Number(rangeInput.value).toFixed(2);}
intensityInput.addEventListener('input',updateLabels);rangeInput.addEventListener('input',updateLabels);updateLabels();

const shaderCode=PUNCTUAL_LIGHTING_WGSL+`
struct LightData {
  positionRange: vec4<f32>,
  emissionInner: vec4<f32>,
  colorIntensity: vec4<f32>,
  mode: vec4<u32>,
  cone: vec4<f32>,
};
struct Scene {
  viewProjection: mat4x4<f32>,
  lights: array<LightData,4>,
};
@group(0) @binding(0) var<uniform> scene: Scene;
struct VertexIn{@location(0) position:vec3<f32>,@location(1) normal:vec3<f32>,@location(2) color:vec3<f32>};
struct VertexOut{@builtin(position) clipPosition:vec4<f32>,@location(0) worldPosition:vec3<f32>,@location(1) normal:vec3<f32>,@location(2) color:vec3<f32>};
@vertex fn vertexMain(input:VertexIn)->VertexOut{
  var output:VertexOut;
  output.clipPosition=scene.viewProjection*vec4<f32>(input.position,1.0);
  output.worldPosition=input.position;
  output.normal=normalize(input.normal);
  output.color=input.color;
  return output;
}
@fragment fn fragmentMain(input:VertexOut)->@location(0) vec4<f32>{
  let n=normalize(input.normal);
  var directLinear=vec3<f32>(0.0);
  for(var i:u32=0u;i<4u;i=i+1u){
    let light=scene.lights[i];
    if(light.mode.y!=0u){
      let factor=punctualIncidentFactor(light.mode.x,input.worldPosition,
        light.positionRange.xyz,light.emissionInner.xyz,light.positionRange.w,
        light.emissionInner.w,light.cone.x);
      let lambert=max(dot(n,factor.xyz),0.0);
      directLinear+=light.colorIntensity.rgb*light.colorIntensity.w*factor.w*lambert;
    }
  }
  return vec4<f32>(input.color*directLinear,1.0);
}
`;

type V3=[number,number,number];
function sub(a:V3,b:V3):V3{return[a[0]-b[0],a[1]-b[1],a[2]-b[2]];}
function dot(a:V3,b:V3):number{return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
function cross(a:V3,b:V3):V3{return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}
function normalize(a:V3):V3{const d=Math.hypot(...a);return d>0?[a[0]/d,a[1]/d,a[2]/d]:[0,0,0];}
function lookAt(eye:V3,target:V3,up:V3):Float32Array{
  const z=normalize(sub(eye,target)),x=normalize(cross(up,z)),y=cross(z,x);
  return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,eye),-dot(y,eye),-dot(z,eye),1]);
}
function perspective(fovy:number,aspect:number,near:number,far:number):Float32Array{
  const f=1/Math.tan(fovy/2),nf=1/(near-far);
  return new Float32Array([f/aspect,0,0,0,0,f,0,0,0,0,far*nf,-1,0,0,near*far*nf,0]);
}
function multiply(a:Float32Array,b:Float32Array):Float32Array{
  const out=new Float32Array(16);
  for(let c=0;c<4;c++)for(let r=0;r<4;r++)out[c*4+r]=a[r]!*b[c*4]!+a[4+r]!*b[c*4+1]!+a[8+r]!*b[c*4+2]!+a[12+r]!*b[c*4+3]!;
  return out;
}
function sphereVertices():Float32Array{
  const centers:V3[]=[[-2.3,0,0],[-1.15,0,0],[0,0,0],[1.15,0,0],[2.3,0,0]];
  const colors:V3[]=[[0.9,0.28,0.2],[0.95,0.65,0.22],[0.25,0.72,0.46],[0.24,0.55,0.92],[0.73,0.35,0.88]];
  const rows=22,cols=30,radius=0.48,out:number[]=[];
  const vertex=(center:V3,color:V3,lat:number,lon:number):number[]=>{
    const n:V3=[Math.sin(lat)*Math.cos(lon),Math.cos(lat),Math.sin(lat)*Math.sin(lon)];
    return[center[0]+n[0]*radius,center[1]+n[1]*radius,center[2]+n[2]*radius,...n,...color];
  };
  for(let s=0;s<centers.length;s++)for(let y=0;y<rows;y++)for(let x=0;x<cols;x++){
    const a=y*Math.PI/rows,b=(y+1)*Math.PI/rows,u=x*2*Math.PI/cols,v=(x+1)*2*Math.PI/cols;
    const p00=vertex(centers[s]!,colors[s]!,a,u),p01=vertex(centers[s]!,colors[s]!,a,v),p10=vertex(centers[s]!,colors[s]!,b,u),p11=vertex(centers[s]!,colors[s]!,b,v);
    out.push(...p00,...p01,...p10,...p01,...p11,...p10);
  }
  return new Float32Array(out);
}
function lightData(index:number,time:number,scale:number,range:number,enabled:boolean):PunctualLighting{
  const orbit=enabled?time:0.7;
  const tau=Math.PI*2;
  if(index===0){
    const position:[number,number,number]=[-1.9+Math.cos(orbit)*1.35,2.1,Math.sin(orbit)*1.4];
    return{type:'point',color:[1,0.42,0.16],intensity:10*scale,position,range};
  }
  if(index===1){
    const position:[number,number,number]=[1.9+Math.cos(orbit+Math.PI)*1.35,1.8,Math.sin(orbit+Math.PI)*1.4];
    return{type:'point',color:[0.16,0.58,1],intensity:11*scale,position,range};
  }
  if(index===2){
    const position:[number,number,number]=[Math.cos(orbit*0.75)*3.2,3.1,2.2+Math.sin(orbit*0.75)*1.1];
    const emission=normalize([-position[0],-position[1],-position[2]]);
    return{type:'spot',color:[1,0.2,0.11],intensity:20*scale,position,emissionDirection:emission,range,innerConeAngle:0.22,outerConeAngle:0.72};
  }
  const position:[number,number,number]=[Math.cos(orbit*0.65+Math.PI)*3.2,3.4,-2.1+Math.sin(orbit*0.65+Math.PI)*1.1];
  const emission=normalize([-position[0],-position[1],-position[2]]);
  return{type:'spot',color:[0.55,0.24,1],intensity:19*scale,position,emissionDirection:emission,range,innerConeAngle:0.2,outerConeAngle:0.68};
}
function packScene(vp:Float32Array,lights:PunctualLighting[],enabled:boolean[]):ArrayBuffer{
  const buffer=new ArrayBuffer(384),f=new Float32Array(buffer),u=new Uint32Array(buffer);
  f.set(vp,0);
  for(let i=0;i<4;i++){
    const light=lights[i]!,base=16+i*20;
    const position=light.type==='directional'?[0,0,0]:light.position;
    const emission=light.type==='point'?[0,0,0]:light.emissionDirection;
    const range=light.type==='directional'?0:light.range??0;
    const inner=light.type==='spot'?light.innerConeAngle:0;
    const outer=light.type==='spot'?light.outerConeAngle:0;
    const kind=light.type==='directional'?0:light.type==='point'?1:2;
    f.set([position[0],position[1],position[2],range],base);
    f.set([emission[0],emission[1],emission[2],inner],base+4);
    f.set([light.color[0],light.color[1],light.color[2],light.intensity],base+8);
    u[base+12]=kind;u[base+13]=enabled[i]?1:0;
    f[base+16]=outer;
  }
  return buffer;
}

async function start():Promise<void>{
  if(!navigator.gpu){statusText('WebGPU unavailable in this browser/context.',true);return;}
  const adapter=await navigator.gpu.requestAdapter();
  if(!adapter){statusText('No WebGPU adapter returned.',true);return;}
  const device=await adapter.requestDevice();activeDevice=device;
  let stopped=false,cleaned=false;
  let cleanup=()=>{if(cleaned)return;cleaned=true;stopped=true;device.destroy();activeDevice=undefined;};
  device.addEventListener('uncapturederror',(event)=>{cleanup();statusText(`Uncaptured GPU error: ${(event as GPUUncapturedErrorEvent).error.message}`,true);});
  void device.lost.then((info)=>{if(cleaned)return;cleanup();statusText(`GPU device lost: ${info.message||info.reason}`,true);});

  const context=canvas.getContext('webgpu');
  if(!context){cleanup();statusText('Could not acquire WebGPU canvas context.',true);return;}
  const gpuContext=context;
  const format=navigator.gpu.getPreferredCanvasFormat();
  context.configure({device,format,alphaMode:'opaque'});
  device.pushErrorScope('validation');
  const module=device.createShaderModule({label:'linear multi punctual light shader',code:shaderCode});
  const info=await module.getCompilationInfo();
  const shaderErrors=info.messages.filter((m)=>m.type==='error');
  if(shaderErrors.length){await device.popErrorScope();cleanup();statusText(shaderErrors.map((m)=>`WGSL ${m.lineNum}:${m.linePos} ${m.message}`).join(' · '),true);return;}
  const pipeline=device.createRenderPipeline({layout:'auto',vertex:{module,entryPoint:'vertexMain',buffers:[{arrayStride:36,attributes:[
    {shaderLocation:0,offset:0,format:'float32x3'},{shaderLocation:1,offset:12,format:'float32x3'},{shaderLocation:2,offset:24,format:'float32x3'},
  ]}]},fragment:{module,entryPoint:'fragmentMain',targets:[{format}]},primitive:{topology:'triangle-list',cullMode:'back'},depthStencil:{format:'depth24plus',depthWriteEnabled:true,depthCompare:'less'}});
  const validation=await device.popErrorScope();
  if(validation){cleanup();statusText(`GPU validation error: ${validation.message}`,true);return;}

  const verts=sphereVertices();
  const vertexBuffer=device.createBuffer({size:verts.byteLength,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST});
  device.queue.writeBuffer(vertexBuffer,0,verts.buffer as ArrayBuffer,verts.byteOffset,verts.byteLength);
  const uniformBuffer=device.createBuffer({size:384,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
  const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:uniformBuffer}}]});
  let depth:GPUTexture|undefined,dw=0,dh=0;
  const eye:V3=[0,3.5,9],view=lookAt(eye,[0,0,0],[0,1,0]),vertexCount=verts.length/9,startTime=performance.now();
  cleanup=()=>{if(cleaned)return;cleaned=true;stopped=true;try{depth?.destroy();vertexBuffer.destroy();uniformBuffer.destroy();}catch{}device.destroy();activeDevice=undefined;};
  window.addEventListener('pagehide',cleanup,{once:true});
  function resize():void{
    const dpr=Math.min(devicePixelRatio||1,2),w=Math.max(1,Math.round(canvas.clientWidth*dpr)),h=Math.max(1,Math.round(canvas.clientHeight*dpr));
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
    if(w!==dw||h!==dh){depth?.destroy();depth=device.createTexture({size:[w,h],format:'depth24plus',usage:GPUTextureUsage.RENDER_ATTACHMENT});dw=w;dh=h;}
  }
  function frame(now:number):void{
    if(stopped)return;
    try{
      resize();
      const elapsed=animateInput.checked?(now-startTime)/1000:0;
      const scale=Number(intensityInput.value),range=Number(rangeInput.value);
      const enabled=checkboxes.map((checkbox)=>checkbox.checked);
      const lights=[0,1,2,3].map((i)=>lightData(i,elapsed,scale,range,enabled[i]!));
      const vp=multiply(perspective(Math.PI/4,canvas.width/canvas.height,0.1,50),view);
      device.queue.writeBuffer(uniformBuffer,0,packScene(vp,lights,enabled));
      const encoder=device.createCommandEncoder();
      const pass=encoder.beginRenderPass({colorAttachments:[{view:gpuContext.getCurrentTexture().createView(),clearValue:{r:0.02,g:0.025,b:0.035,a:1},loadOp:'clear',storeOp:'store'}],depthStencilAttachment:{view:depth!.createView(),depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
      pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.setVertexBuffer(0,vertexBuffer);pass.draw(vertexCount);pass.end();
      device.queue.submit([encoder.finish()]);requestAnimationFrame(frame);
    }catch(error){cleanup();statusText(`Render failed: ${String(error)}`,true);}
  }
  statusText('WebGPU ready · linear direct-light accumulation, no ambient term');
  requestAnimationFrame(frame);
}
document.querySelector<HTMLButtonElement>('#check')!.addEventListener('click',()=>{
  try{statusText(runPunctualMultilightInvariants());}catch(error){statusText(String(error),true);}
});
void start().catch((error)=>{activeDevice?.destroy();activeDevice=undefined;statusText(`Startup failed: ${String(error)}`,true);});
