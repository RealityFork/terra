import { invertWebGpuViewProjection, type TerraRenderTarget, type TerraTerrainDraw } from '@realityfork/terra/render';
import { cascadeLengths, cascadeSize, shipSpeed } from './spectrum.js';
import source from './sea.wgsl?raw';

export const sunlight = (() => {
  const length = Math.hypot(-.48,.087,-.88);
  return [-.48/length,.087/length,-.88/length] as const;
})();
const format: GPUTextureFormat='rgba16float';
const cells=228;
const halfLength=cascadeSize*cascadeSize*4;

function grid() {
  const width=cells+1;
  const positions=new Float32Array(width*width*3);
  const indices=new Uint32Array(cells*cells*6);
  const curve=(x:number)=>Math.sign(x)*(Math.abs(x)*68+Math.abs(x)**11*7400);
  const spacing=(x:number)=>(68+81400*Math.abs(x)**10)*2/cells;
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
export type OceanState = { z:number; y:number; pitch:number; roll:number; strength:number; time:number };

export async function createWater(device: GPUDevice) {
  const shader=device.createShaderModule({label:'Black Fairway atmosphere and ocean',code:source});
  const log=await shader.getCompilationInfo();
  const errors=log.messages.filter(message=>message.type==='error');
  if(errors.length)throw Error(errors.map(error=>'WGSL '+error.lineNum+': '+error.message).join('\n'));
  const [sky,water]=await Promise.all([
    device.createRenderPipelineAsync({label:'Black Fairway atmosphere',layout:'auto',
      vertex:{module:shader,entryPoint:'skyVertex'},fragment:{module:shader,entryPoint:'skyColor',targets:[{format}]},
      depthStencil:{format:'depth24plus',depthWriteEnabled:false,depthCompare:'always'}}),
    device.createRenderPipelineAsync({label:'Black Fairway spectral water',layout:'auto',
      vertex:{module:shader,entryPoint:'waterVertex',buffers:[{arrayStride:12,attributes:[{shaderLocation:0,format:'float32x3',offset:0}]}]},
      fragment:{module:shader,entryPoint:'waterColor',targets:[{format}]},primitive:{cullMode:'none'},
      depthStencil:{format:'depth24plus',depthWriteEnabled:true,depthCompare:'less'}}),
  ]);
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
  const fieldSampler=device.createSampler({magFilter:'linear',minFilter:'linear',addressModeU:'repeat',addressModeV:'repeat'});
  const mirrorSampler=device.createSampler({magFilter:'linear',minFilter:'linear'});
  const uniform=new Float32Array(64);
  const frame=device.createBuffer({label:'Ocean frame',size:uniform.byteLength,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
  const half=new Uint16Array(halfLength);
  const skyBind=device.createBindGroup({layout:sky.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:frame}}]});
  let waterBind: GPUBindGroup | undefined;
  let skyOnly=false;

  const draw: TerraTerrainDraw = {
    gpuBytes:positions.byteLength+indices.byteLength+texture.width*texture.height*texture.depthOrArrayLayers*8+uniform.byteLength,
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
      vertex.destroy();index.destroy();frame.destroy();texture.destroy();
    },
  };
  return {
    draw,
    setMirror(target: TerraRenderTarget) {
      waterBind=device.createBindGroup({layout:water.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:frame}},{binding:1,resource:fieldView},{binding:2,resource:fieldSampler},
        {binding:3,resource:target.view},{binding:4,resource:mirrorSampler},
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
      uniform.set([state.strength, Math.round(pose.eye[0]/4)*2, Math.round((pose.eye[2]+state.z)/4)*2,state.z],52);
      uniform.set([state.y,state.pitch,state.roll,shipSpeed],56);
      uniform.set([...sunlight,reflection?-1:1],60);
      device.queue.writeBuffer(frame,0,uniform);
    },
  };
}
