import trace from '../src/terra/gi/trace.wgsl?raw';
import {packGiBvh,type GpuGiTriangle} from '../src/terra/gi/gpu-geometry.ts';
import {buildBVH} from '../src/terra/gi/geometry.ts';
const button=document.querySelector<HTMLButtonElement>('#run')!,result=document.querySelector<HTMLElement>('#result')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined;
 try{
  const mask=(layer:number)=>({layer,uv0:[0,0] as const,uv1:[1,0] as const,uv2:[.5,1] as const,cutoff:.5,factor:1,vertexAlpha:[1,1,1] as const});
  const triangles:GpuGiTriangle[]=[
   {id:10,materialId:3,p0:[-1,-1,1],p1:[1,-1,1],p2:[0,1,1],alphaMask:()=>false,gpuAlpha:mask(0)},
   {id:11,materialId:4,p0:[-1,-1,2],p1:[1,-1,2],p2:[0,1,2],alphaMask:()=>true,gpuAlpha:mask(1)},
   {id:12,materialId:5,p0:[3,-1,2],p1:[5,-1,2],p2:[4,1,2],gpuAlpha:mask(5)},
   {id:13,materialId:6,p0:[-1,19,2],p1:[1,19,2],p2:[0,21,2]},
   {id:14,materialId:7,p0:[-1,-21,2],p1:[1,-21,2],p2:[0,-19,2]},
  ];
  const packed=packGiBvh(triangles),cpu=buildBVH(triangles),reference=cpu.traceClosest({origin:[0,0,0],direction:[0,0,1]});
  if(packed.nodeCount<3)throw Error('fixture did not exercise internal BVH nodes');
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');device=await adapter.requestDevice();const d=device;
  d.pushErrorScope('validation');
  const source=trace+`
@group(1) @binding(0) var<storage,read_write> results:array<vec4u>;
@compute @workgroup_size(1) fn main(){
 let a=giTraceClosest(vec3f(0),vec3f(0,0,1),0.001,10.0);
 results[0]=vec4u(a.status,a.triangleId,a.materialId,bitcast<u32>(a.distance));
 results[1]=vec4u(bitcast<u32>(a.barycentric.x),bitcast<u32>(a.barycentric.y),bitcast<u32>(a.barycentric.z),0u);
 results[2]=vec4u(giTraceAny(vec3f(0),vec3f(0,0,1),0.001,1.5),
  giTraceAny(vec3f(0),vec3f(0,0,1),0.001,2.5),
  giTraceClosest(vec3f(4,0,0),vec3f(0,0,1),0.001,10.0).status,
  giTraceClosest(vec3f(8,0,0),vec3f(0,0,1),0.001,10.0).status);
}`;
  const module=d.createShaderModule({code:source}),info=await module.getCompilationInfo();
  if(info.messages.some(x=>x.type==='error'))throw Error(info.messages.map(x=>x.lineNum+': '+x.message).join('; '));
  const pipeline=await d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}});
  function storage(data:ArrayBuffer){const buffer=d.createBuffer({size:data.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});
   new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data));buffer.unmap();return buffer;}
  const nodes=storage(packed.nodes),geometry=storage(packed.triangles),out=d.createBuffer({size:48,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
  const read=d.createBuffer({size:48,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  const atlas=d.createTexture({size:[1,1,2],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
  d.queue.writeTexture({texture:atlas,origin:[0,0,0]},new Uint8Array([255,255,255,0]),{bytesPerRow:4},[1,1,1]);
  d.queue.writeTexture({texture:atlas,origin:[0,0,1]},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1,1]);
  const group0=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:nodes}},
   {binding:1,resource:{buffer:geometry}},{binding:2,resource:atlas.createView({dimension:'2d-array'})},{binding:3,resource:d.createSampler()}]});
  const group1=d.createBindGroup({layout:pipeline.getBindGroupLayout(1),entries:[{binding:0,resource:{buffer:out}}]});
  const encoder=d.createCommandEncoder(),pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group0);pass.setBindGroup(1,group1);pass.dispatchWorkgroups(1);pass.end();
  encoder.copyBufferToBuffer(out,0,read,0,48);d.queue.submit([encoder.finish()]);await read.mapAsync(GPUMapMode.READ);
  const bytes=read.getMappedRange().slice(0),u=new Uint32Array(bytes),f=new Float32Array(bytes);read.unmap();
  if(!reference||u[0]!==1||u[1]!==reference.triangleId||u[2]!==4||Math.abs(f[3]!-reference.distance)>1e-5||
   Math.abs(f[4]!+f[5]!+f[6]!-1)>1e-5||u[8]!==0||u[9]!==1||u[10]!==2||u[11]!==0)
   throw Error('GPU BVH mismatch: '+JSON.stringify({ints:Array.from(u),floats:Array.from(f),reference}));
  const error=await d.popErrorScope();if(error)throw error;
  nodes.destroy();geometry.destroy();out.destroy();read.destroy();atlas.destroy();
  result.textContent='PASS: GPU closest-hit, barycentrics, alpha mask, bounded any-hit, invalid-mask status, CPU parity.';
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{device?.destroy();button.disabled=false;}
})();};
