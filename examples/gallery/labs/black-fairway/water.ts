import { invertWebGpuViewProjection, type TerraRenderTarget, type TerraTerrainDraw } from '@realityfork/terra/render';
import { cascadeLengths, cascadeSize, shipSpeed } from './spectrum.js';
import source from './sea.wgsl?raw';
import horizon from './horizon.wgsl?raw';

function direction(x:number,y:number,z:number){
  const length=Math.hypot(x,y,z);
  return [x/length,y/length,z/length] as const;
}
export const sunlight=direction(-.54,.063,-.84);
export const moonlight=direction(-.54,.169,-.84);
const format: GPUTextureFormat='rgba16float';
const cells=228;
const halfLength=cascadeSize*cascadeSize*4;

async function compile(device:GPUDevice,label:string,code:string) {
  const shader=device.createShaderModule({label,code});
  const log=await shader.getCompilationInfo();
  const errors=log.messages.filter(message=>message.type==='error');
  if(errors.length)throw Error(errors.map(error=>label+' WGSL '+error.lineNum+': '+error.message).join('\n'));
  return shader;
}

// Keep the expensive optical-depth integration out of both per-frame passes.
const skyWidth=3072, skyHeight=768;
async function bakeHorizon(device: GPUDevice) {
  const shader=await compile(device,'Black Fairway cloud bank',horizon);
  const pipeline=await device.createComputePipelineAsync({
    label:'Black Fairway horizon bake',layout:'auto',compute:{module:shader,entryPoint:'paintSky'},
  });
  const result=device.createTexture({
    label:'HDR sky and distant headlands',size:[skyWidth,skyHeight],format:'rgba16float',
    usage:GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING,
  });
  const cells=device.createTexture({
    label:'Cloud and foam noise lattice',size:[64,64,64],dimension:'3d',format:'r8unorm',
    usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST,
  });
  const lights=device.createBuffer({size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
  try {
    let seed=63871;
    const random=new Uint8Array(64**3);
    for(let i=0;i<random.length;i++){
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      random[i]=seed>>>24;
    }
    device.queue.writeTexture({texture:cells},random,{bytesPerRow:64,rowsPerImage:64},[64,64,64]);
    device.queue.writeBuffer(lights,0,new Float32Array([...sunlight,0,...moonlight,0]));
    const sampler=device.createSampler({addressModeU:'repeat',addressModeV:'repeat',addressModeW:'repeat',
      magFilter:'linear',minFilter:'linear'});
    const encoder=device.createCommandEncoder();
    const pass=encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
      {binding:0,resource:cells.createView()},{binding:1,resource:sampler},
      {binding:2,resource:result.createView()},{binding:3,resource:{buffer:lights}},
    ]}));
    pass.dispatchWorkgroups(skyWidth/8,skyHeight/8);
    pass.end();
    device.queue.submit([encoder.finish()]);
    // Keep the 64³ noise volume for foam on the displaced wave faces.
    return {horizonMap:result, foamNoise:cells};
  } catch(error) {
    cells.destroy();
    result.destroy();
    throw error;
  } finally {
    lights.destroy();
  }
}

function grid() {
  const width=cells+1;
  const positions=new Float32Array(width*width*3);
  const indices=new Uint32Array(cells*cells*6);
  const curve=(x:number)=>Math.sign(x)*(Math.abs(x)*32+Math.abs(x)**3*78+Math.abs(x)**19*7400);
  const spacing=(x:number)=>(32+234*x*x+140600*Math.abs(x)**18)*2/cells;
  let index=0;
  for(let z=0;z<width;z++)for(let x=0;x<width;x++){
    const u=2*x/cells-1, v=2*z/cells-1, i=z*width+x;
    positions.set([curve(u),curve(v),Math.max(spacing(u),spacing(v))],i*3);
    if(x<cells&&z<cells){indices.set([i,i+width,i+1,i+1,i+width,i+width+1],index);index+=6;}
  }
  return {positions,indices};
}

function halfFloat(bits: number) {
  const sign=(bits>>>16)&0x8000;
  const exp=((bits>>>23)&255)-112;
  const mantissa=bits&0x7fffff;
  if(exp<=0){
    if(exp< -10)return sign;
    return sign|(((mantissa|0x800000)+(1<<(13-exp))) >>> (14-exp));
  }
  if(exp>=31)return sign|0x7bff;
  return sign|((exp<<10)+((mantissa+0x1000)>>>13));
}

export type OceanPose = { readonly clip: Float32Array; readonly skyClip?: Float32Array; readonly eye: readonly [number,number,number] };
export type OceanState = { z:number; y:number; pitch:number; roll:number; strength:number; time:number; night:boolean };

export async function createWater(device: GPUDevice) {
  const shader=await compile(device,'Black Fairway atmosphere and ocean',source);
  const [sky,water]=await Promise.all([
    device.createRenderPipelineAsync({label:'Black Fairway atmosphere',layout:'auto',
      vertex:{module:shader,entryPoint:'skyVertex'},fragment:{module:shader,entryPoint:'skyColor',targets:[{format}]},
      depthStencil:{format:'depth24plus',depthWriteEnabled:false,depthCompare:'always'}}),
    device.createRenderPipelineAsync({label:'Black Fairway spectral water',layout:'auto',
      vertex:{module:shader,entryPoint:'waterVertex',buffers:[{arrayStride:12,attributes:[{shaderLocation:0,format:'float32x3',offset:0}]}]},
      fragment:{module:shader,entryPoint:'waterColor',targets:[{format}]},primitive:{cullMode:'none'},
      depthStencil:{format:'depth24plus',depthWriteEnabled:true,depthCompare:'less'}}),
  ]);
  const {horizonMap,foamNoise}=await bakeHorizon(device);
  const foamView=foamNoise.createView();
  const horizonBindings=[
    {binding:5,resource:horizonMap.createView()},
    {binding:6,resource:device.createSampler({magFilter:'linear',minFilter:'linear',addressModeU:'repeat'})},
  ];
  const {positions,indices}=grid();
  const vertex=device.createBuffer({label:'Ocean vertices',size:positions.byteLength,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST});
  const index=device.createBuffer({label:'Ocean indices',size:indices.byteLength,usage:GPUBufferUsage.INDEX|GPUBufferUsage.COPY_DST});
  device.queue.writeBuffer(vertex,0,positions);
  device.queue.writeBuffer(index,0,indices);
  const texture=device.createTexture({
    label:'Ocean FFT cascades',size:[cascadeSize,cascadeSize,cascadeLengths.length],format:'rgba16float',
    usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST,
  });
  const fieldView=texture.createView({dimension:'2d-array'});
  const fieldSampler=device.createSampler({magFilter:'linear',minFilter:'linear',addressModeU:'repeat',addressModeV:'repeat',addressModeW:'repeat'});
  const mirrorSampler=device.createSampler({magFilter:'linear',minFilter:'linear'});
  const uniform=new Float32Array(68);
  const frame=device.createBuffer({label:'Ocean frame',size:uniform.byteLength,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
  const half=new Uint16Array(halfLength);
  const skyBind=device.createBindGroup({layout:sky.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:frame}},...horizonBindings]});
  let waterBind: GPUBindGroup | undefined;
  let skyOnly=false;

  const draw: TerraTerrainDraw = {
    gpuBytes:positions.byteLength+indices.byteLength+texture.width*texture.height*texture.depthOrArrayLayers*8+uniform.byteLength+skyWidth*skyHeight*8
      +foamNoise.width*foamNoise.height*foamNoise.depthOrArrayLayers,
    setMesh(){},
    encode(pass) {
      pass.setPipeline(sky);
      pass.setBindGroup(0,skyBind);
      pass.draw(3);
      if(skyOnly || !waterBind)return 0;
      pass.setPipeline(water);
      pass.setBindGroup(0,waterBind);
      pass.setVertexBuffer(0,vertex);
      pass.setIndexBuffer(index,'uint32');
      pass.drawIndexed(indices.length);
      return indices.length/3;
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(()=>{});
      vertex.destroy();index.destroy();frame.destroy();texture.destroy();horizonMap.destroy();foamNoise.destroy();
    },
  };
  return {
    draw,
    setMirror(target: TerraRenderTarget) {
      waterBind=device.createBindGroup({layout:water.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:frame}},{binding:1,resource:fieldView},{binding:2,resource:fieldSampler},
        {binding:3,resource:target.view},{binding:4,resource:mirrorSampler},...horizonBindings,
        {binding:7,resource:foamView},
      ]});
    },
    upload(fields: readonly Float32Array[]) {
      fields.forEach((field,z)=>{
        const bits=new Uint32Array(field.buffer,field.byteOffset,field.length);
        for(let i=0;i<half.length;i++)half[i]=halfFloat(bits[i]!);
        device.queue.writeTexture({texture,origin:[0,0,z]},half,{bytesPerRow:cascadeSize*8},[cascadeSize,cascadeSize]);
      });
    },
    frame(pose: OceanPose, mirror: OceanPose, state: OceanState, reflection: boolean) {
      skyOnly=reflection;
      uniform.set(pose.clip,0);
      uniform.set(invertWebGpuViewProjection(pose.skyClip??pose.clip),16);
      uniform.set(mirror.clip,32);
      uniform.set([...pose.eye,state.time],48);
      uniform.set([state.strength, pose.eye[0]*.63, pose.eye[2]*.63+state.z*.37,state.z],52);
      uniform.set([state.y,state.pitch,state.roll,shipSpeed],56);
      uniform.set([...sunlight,reflection?-1:1],60);
      uniform.set([...moonlight,Number(state.night)],64);
      device.queue.writeBuffer(frame,0,uniform);
    },
  };
}
