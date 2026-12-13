import {exactWorldGiDeterminantSign} from './support/terra/world-gi-determinant-oracle.ts';
import {WORLD_GI_BVH_TRAVERSAL_WGSL} from '../src/terra/gi/world/geometry/world-gi-bvh-traversal.ts';
const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
/** Extracted combined-2K Sponza original triangles. Both nodes and ancestors
 * are translation-only. The inverse translation is reconstructed from glTF
 * metadata, not captured from the original GPU frame. This fixture checks the
 * determinant and a strict parallel-slab miss, not whole-BVH traversal. */
const cases=[
 {range:461,ids:[350,348,4,4],node:110,mesh:105,indices:[8,9,10],origin:[-2.7217769623,3.385308981,-3.3376858234],translation:[1.44625366,13.4524632,.0494467169],
  points:[[-9.034539222717285,2.1645092964172363,2.9315097332000732],[-9.034543991088867,2.1645092964172363,5.644186973571777],[-9.034543991088867,-2.172184944152832,5.644185543060303]],outsideAxis:0,exactSign:1},
 {range:401,ids:[314,313,1,34],node:96,mesh:92,indices:[62,63,51],origin:[.3916104734,3.9450016022,2.4851133823],translation:[.1390631,7.85508871,.114630125],
  points:[[-.0007263183360919356,-2.4565844535827637,-3.5475590229034424],[-.000725707970559597,-1.9709930419921875,-3.5475590229034424],[2.1569316387176514,-1.9719843864440918,-3.5475594997406006]],outsideAxis:2,exactSign:-1},
 {range:88,ids:[68,68,2,213],node:26,mesh:23,indices:[237,226,225],origin:[8.485548973,.582007408,6.024690151],translation:[2.00932121,2.16936851,-.03623718],
  points:[[9.738771438598633,1.1078957319259644,6.061928749084473],[9.738770484924316,.8237482905387878,6.061928749084473],[4.98148775100708,.8237482905387878,6.061927318572998]],outsideAxis:2,exactSign:1},
] as const;
const edgeX=Math.fround(Math.max(...cases[0].points.map(p=>p[0]))+Math.fround(cases[0].translation[0]));
const checks=[
 {source:cases[0],origin:cases[0].origin,ray:[0,1,0],scale:1,expected:true,name:'real461'},
 {source:cases[1],origin:cases[1].origin,ray:[0,1,0],scale:1,expected:true,name:'real401'},
 {source:cases[2],origin:cases[2].origin,ray:[0,1,0],scale:1,expected:true,name:'real88-small-gap'},
 {source:cases[0],origin:[edgeX+.000001,cases[0].origin[1],4],ray:[0,1,0],scale:1,expected:false,name:'withinMargin'},
 {source:cases[0],origin:cases[0].origin,ray:[0,1,0],scale:2,expected:false,name:'nonTranslation'},
 {source:cases[0],origin:[cases[0].origin[0],cases[0].origin[1],4],ray:[1.401298464324817e-45,1,0],scale:1,expected:false,name:'subnormalRay'},
];
const shader=WORLD_GI_BVH_TRAVERSAL_WGSL+'\n'+`
struct Input {p0:vec4f,p1:vec4f,p2:vec4f,origin:vec4f,ray:vec4f,inverse:mat4x4f,model:mat4x4f}
struct Result {localOrigin:vec4f,localRay:vec4f,determinant:vec4f}
@group(1) @binding(0) var<storage,read> inputs:array<Input>;
@group(1) @binding(1) var<storage,read_write> results:array<Result>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=arrayLength(&inputs)||i>=arrayLength(&results)){return;}let v=inputs[i];
 let localOrigin=(v.inverse*vec4f(v.origin.xyz,1.0)).xyz;
 let localRay=(v.inverse*vec4f(v.ray.xyz,0.0)).xyz;
 let determinant=dot(v.p1.xyz-v.p0.xyz,cross(localRay,v.p2.xyz-v.p0.xyz));
 let reason=select(0.0,6.0,determinant!=0.0&&abs(determinant)<1e-8);
 results[i].localOrigin=vec4f(localOrigin,0);results[i].localRay=vec4f(localRay,0);results[i].determinant=vec4f(determinant,reason,select(0.0,1.0,terraWorldTranslationSeparated(v.model,v.origin.xyz,v.ray.xyz,v.p0.xyz,v.p1.xyz,v.p2.xyz)),0);
}
`;
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,status='fail',message='';const buffers:GPUBuffer[]=[],pending=new Set<Promise<unknown>>(),errors:string[]=[],deadline=performance.now()+30000;
 async function wait<T>(p:Promise<T>,label:string):Promise<T>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;try{
  return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),Math.max(0,deadline-performance.now()));})]);}finally{clearTimeout(timer);}}
 try{
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(e){void opening.then(late=>late.destroy(),()=>undefined);throw e;}const d=device;
  d.addEventListener('uncapturederror',e=>errors.push(e.error.message));void d.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  const data=new Float32Array(checks.length*52);
  checks.forEach((check,i)=>{const c=check.source,at=i*52;for(let p=0;p<3;p++)data.set(c.points[p]!,at+p*4);
   data.set(check.origin,at+12);data.set(check.ray,at+16);
   data.set([1/check.scale,0,0,0,0,1,0,0,0,0,1,0,-c.translation[0]/check.scale,-c.translation[1],-c.translation[2],1],at+20);
   data.set([check.scale,0,0,0,0,1,0,0,0,0,1,0,...c.translation,1],at+36);});
  const make=(size:number,usage:GPUBufferUsageFlags,initial?:Float32Array)=>{const b=d.createBuffer({size,usage,mappedAtCreation:!!initial});buffers.push(b);
   if(initial){new Float32Array(b.getMappedRange()).set(initial);b.unmap();}return b;};
  const input=make(data.byteLength,GPUBufferUsage.STORAGE,data),result=make(checks.length*48,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),read=make(checks.length*48,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
  d.pushErrorScope('validation');const module=d.createShaderModule({code:shader}),info=await wait(module.getCompilationInfo(),'shader');
  const bad=info.messages.filter(x=>x.type==='error');if(bad.length)throw Error(bad.map(x=>x.message).join(' | '));
  const pipeline=await wait(d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}}),'pipeline');
  const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(1),entries:[{binding:0,resource:{buffer:input}},{binding:1,resource:{buffer:result}}]});
  const encoder=d.createCommandEncoder(),pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(1,group);pass.dispatchWorkgroups(checks.length);pass.end();encoder.copyBufferToBuffer(result,0,read,0,checks.length*48);d.queue.submit([encoder.finish()]);
  await wait(read.mapAsync(GPUMapMode.READ),'map');const out=new Float32Array(read.getMappedRange().slice(0));read.unmap();
  const validation=await wait(d.popErrorScope(),'validation');if(validation)throw Error(validation.message);
  const observations=checks.map((check,i)=>{const c=check.source,at=i*12,localOrigin=Array.from(out.slice(at,at+3)),localRay=Array.from(out.slice(at+4,at+7)),det=out[at+8]!,reason=out[at+9]!,separated=out[at+10]===1;
   const sign=exactWorldGiDeterminantSign([...c.points[0]],[...c.points[1]],[...c.points[2]],localRay);
   if(separated!==check.expected)throw Error('unsafe separation result '+JSON.stringify({check,localOrigin,localRay,det,reason,sign,separated}));
   if(i<3&&(sign!==c.exactSign||reason!==6))throw Error('actual determinant changed '+JSON.stringify({check,det,reason,sign}));
   return {name:check.name,range:c.range,ids:c.ids,localOrigin,localRay,det,reason,exactSign:sign,separated};});
  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));status='pass';
  message=JSON.stringify({observations,scope:'production separation predicate on real triangles and margin, scaled transform and subnormal controls; standalone predicate, not full traversal or performance'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const b of buffers)b.destroy();device.destroy();}})();
  let timer=0;const done=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(done?'':' (cleanup pending)');button.disabled=!done;}
})();};
