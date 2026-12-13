import {prepareAttributeAwareLods} from '../engine-lab.ts';
import {viewerAttributeAwareLodTargets} from '../engine-lab.ts';
import {createMixedSceneFrustum} from '../engine-lab.ts';

export interface FoundryLodSettings { capacity: number; pixelTolerance: number }

// Only positions enter the capture pass. The six cube sides share coincident positions
// at their edges, with no UV or normal seam to preserve in the LOD simplifier.
export function prepareFoundryLevels(positions:Float32Array, indices:Uint16Array) {
  const unique=new Map<string,number>(), packed:number[]=[];
  const remap=new Uint32Array(positions.length/3);
  for(let i=0;i<remap.length;i++){
    const p=positions.subarray(3*i,3*i+3), key=p.join('/');
    let slot=unique.get(key);
    if(slot===undefined){slot=packed.length/3;unique.set(key,slot);packed.push(...p);}
    remap[i]=slot;
  }
  const input={positions:Float32Array.from(packed),indices:Uint32Array.from(indices,i=>remap[i]!),attributes:{}};
  const targets=viewerAttributeAwareLodTargets(indices.length/3,'public-coarse');
  const prepared=prepareAttributeAwareLods(input,{targetTriangleCounts:targets});
  if(prepared.levels.length<2)throw Error('Foundry Nanite Lite could not prepare reduced geometry');
  return prepared.levels;
}

export async function createFoundryNanite(device:GPUDevice,bodies:GPUBuffer,meshPipeline:GPURenderPipeline,
  positions:Float32Array,indices:Uint16Array,settings:FoundryLodSettings){
  const {capacity,pixelTolerance}=settings;
  const cpuLevels=prepareFoundryLevels(positions,indices);
  const owned:GPUBuffer[]=[];
  function allocate(label:string,size:number,usage:GPUBufferUsageFlags){
    const buffer=device.createBuffer({label,size,usage}); owned.push(buffer);return buffer;
  }
  function upload(label:string,bytes:Float32Array<ArrayBufferLike>|Uint32Array<ArrayBufferLike>,usage:GPUBufferUsageFlags){
    const buffer=allocate(label,bytes.byteLength,usage|GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(buffer,0,new Uint8Array(bytes.buffer as ArrayBuffer,bytes.byteOffset,bytes.byteLength));
    return buffer;
  }
  const frustum=createMixedSceneFrustum(device,capacity,64,meshPipeline.getBindGroupLayout(2),pixelTolerance);
  try{
    const bounds=[Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity];
    const levels=cpuLevels.map((level,i)=>{
      for(let j=0;j<level.positions.length;j+=3)for(let k=0;k<3;k++){
        bounds[k]=Math.min(bounds[k]!,level.positions[j+k]!);
        bounds[k+3]=Math.max(bounds[k+3]!,level.positions[j+k]!);
      }
      return {vertex:upload('Foundry LOD vertices '+i,level.positions,GPUBufferUsage.VERTEX),
        index:upload('Foundry LOD indices '+i,level.indices,GPUBufferUsage.INDEX),
        indexFormat:'uint32' as const,indexCount:level.indices.length,objectSpaceErrorBound:level.objectSpaceErrorBound};
    });
    const models=allocate('Foundry GPU model matrices',capacity*64,GPUBufferUsage.STORAGE);
    const slots=upload('Foundry instance slots',Uint32Array.from({length:capacity},(_,i)=>i),GPUBufferUsage.STORAGE);
    frustum.prepare(models,slots);
    const params=allocate('Foundry LOD parameters',16,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    const module=device.createShaderModule({code:`
      struct Params {count:u32,scale:f32}
      @group(0) @binding(0) var<storage,read> bodies:array<vec4f>;
      @group(0) @binding(1) var<storage,read_write> models:array<mat4x4f>;
      @group(0) @binding(2) var<uniform> params:Params;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        if(id.x>=params.count){return;}
        let p=bodies[2u*id.x];let s=p.w*params.scale;
        models[id.x]=mat4x4f(vec4f(s,0,0,0),vec4f(0,s,0,0),vec4f(0,0,s,0),vec4f(p.xyz,1));
      }`});
    const convert=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}});
    const inputs=device.createBindGroup({layout:convert.getBindGroupLayout(0),entries:[bodies,models,params].map((buffer,binding)=>({binding,resource:{buffer}}))});
    const empty=device.createBindGroup({layout:meshPipeline.getBindGroupLayout(1),entries:[]});
    const source={indexCount:indices.length,mixedLod:{levels,bounds}};
    const args=new ArrayBuffer(16),u32=new Uint32Array(args),f32=new Float32Array(args);
    let active=0,previousScale=NaN;
    return {
      encode(encoder:GPUCommandEncoder,count:number,scale:number,clip:Float32Array,width:number,height:number){
        if(count>capacity)throw Error('Foundry instance count exceeds the allocated LOD pool');
        if(count!==active || scale!==previousScale){
          u32[0]=count;f32[1]=scale;device.queue.writeBuffer(params,0,args);
          if(count!==active)frustum.setBatches([{source,first:0,count}]);
          active=count;previousScale=scale;
        }
        const pass=encoder.beginComputePass({label:'Foundry GPU transforms for Nanite Lite'});
        pass.setPipeline(convert);pass.setBindGroup(0,inputs);pass.dispatchWorkgroups(Math.ceil(count/64));pass.end();
        frustum.invalidateModels();
        if(!frustum.encode(encoder,clip,width,height))throw Error('Foundry Nanite Lite selector unavailable');
      },
      draw(pass:GPURenderPassEncoder){
        pass.setBindGroup(1,empty);
        for(const [i,level] of levels.entries()){
          pass.setVertexBuffer(0,level.vertex);pass.setIndexBuffer(level.index,'uint32');
          frustum.draw(pass,0,i);
        }
      },
      submitted(){frustum.markSubmitted();},
      async counters(){
        const size=levels.length*20;
        const read=device.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        try{
          const enc=device.createCommandEncoder();frustum.copyDrawCommands(enc,read);device.queue.submit([enc.finish()]);
          await read.mapAsync(GPUMapMode.READ);const cmd=new Uint32Array(read.getMappedRange());
          const used=levels.map((level,i)=>({triangles:cmd[i*5]!/3,instances:cmd[i*5+1]!,objectSpaceError:level.objectSpaceErrorBound}));
          read.unmap();
          const visible=used.reduce((n,l)=>n+l.instances,0);
          return {pixelTolerance,levels:used,visible,culled:active-visible,triangles:used.reduce((n,l)=>n+l.triangles*l.instances,0)};
        }finally{read.destroy();}
      },
      dispose(){frustum.dispose();for(const b of owned)b.destroy();}
    };
  }catch(e){frustum.dispose();for(const b of owned)b.destroy();throw e;}
}

export const foundryNaniteVertex = `
@group(2) @binding(0) var<storage,read> foundryModels: array<mat4x4f>;
@group(2) @binding(1) var<storage,read> foundryVisible: array<u32>;
@vertex fn naniteMesh(@location(0) local: vec3f, @builtin(instance_index) index:u32) -> MeshVertex {
  let slot=foundryVisible[index];
  let world=foundryModels[slot]*vec4f(local,1);
  let p=frame.view*world;
  return MeshVertex(frame.projection*p,p.xyz,(frame.view*vec4f(local,0)).xyz,slot);
}

`;
