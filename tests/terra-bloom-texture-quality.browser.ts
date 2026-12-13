import {
  createTerraTextureBloomQuality,
  terraTextureBloomQualityCpu,
  type TerraTextureBloomQualityPreset,
} from '../src/terra/postprocess/bloom-texture-quality.ts';

declare global {
  interface Window { runTerraTextureBloomQualityFixture(): Promise<unknown>; }
}

function halfBits(value:number):number {
  const bits=new Uint32Array(new Float32Array([value]).buffer)[0]!;
  const sign=(bits>>>16)&0x8000;let exponent=((bits>>>23)&0xff)-112;let mantissa=bits&0x7fffff;
  if(exponent<=0){if(exponent< -10)return sign;mantissa=(mantissa|0x800000)>>>(1-exponent);return sign|((mantissa+0x1000)>>>13);}
  if(exponent>=31)return sign|0x7c00;
  mantissa+=0x1000;if(mantissa&0x800000){mantissa=0;exponent++;}
  if(exponent>=31)return sign|0x7c00;
  return sign|(exponent<<10)|(mantissa>>>13);
}
function fromHalf(value:number):number {
  const sign=value&0x8000?-1:1,exponent=(value>>>10)&31,mantissa=value&1023;
  if(exponent===0)return sign*(mantissa===0?0:mantissa*2**-24);
  if(exponent===31)return mantissa===0?sign*Infinity:NaN;
  return sign*(1+mantissa/1024)*2**(exponent-15);
}
async function readback(device:GPUDevice,texture:GPUTexture,w:number,h:number):Promise<Float32Array>{
  const row=Math.ceil(w*8/256)*256;
  const buffer=device.createBuffer({size:row*h,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  try{
    const encoder=device.createCommandEncoder();
    encoder.copyTextureToBuffer({texture},{buffer,bytesPerRow:row,rowsPerImage:h},{width:w,height:h,depthOrArrayLayers:1});
    device.queue.submit([encoder.finish()]);await buffer.mapAsync(GPUMapMode.READ);
    const raw=new Uint16Array(buffer.getMappedRange()),out=new Float32Array(w*h*4),stride=row/2;
    for(let y=0;y<h;y++)for(let x=0;x<w*4;x++)out[y*w*4+x]=fromHalf(raw[y*stride+x]!);
    buffer.unmap();return out;
  }finally{buffer.destroy();}
}
async function run():Promise<unknown>{
  const status=document.querySelector<HTMLElement>('#status')!;
  const results=document.querySelector<HTMLElement>('#results')!;
  const adapter=await navigator.gpu?.requestAdapter();
  const device=await adapter?.requestDevice();
  if(!device)throw new Error('WebGPU adapter/device unavailable');
  const cases:{width:number;height:number;name:string}[]=[
    {width:17,height:9,name:'odd impulse'},
    {width:64,height:32,name:'broad impulse'},
  ];
  const presets:TerraTextureBloomQualityPreset[]=['low','medium','high'];
  const rows:unknown[]=[];
  for(const item of cases){
    const bloomOptions={threshold:1,knee:0.5,intensity:item.name==='odd impulse'?1_000_000:0.8};
    const sourcePixels=new Float32Array(item.width*item.height*4);
    for(let p=0;p<item.width*item.height;p++){sourcePixels[p*4+3]=0.37;sourcePixels[p*4]=0.05;}
    const cx=Math.floor(item.width/2),cy=Math.floor(item.height/2),hot=(cy*item.width+cx)*4;
    sourcePixels[hot]=16;sourcePixels[hot+1]=7;sourcePixels[hot+2]=2;
    const source=device.createTexture({size:[item.width,item.height],format:'rgba16float',usage:GPUTextureUsage.COPY_DST|GPUTextureUsage.TEXTURE_BINDING});
    const packed=new Uint16Array(sourcePixels.length);
    for(let i=0;i<packed.length;i++)packed[i]=halfBits(sourcePixels[i]!);
    device.queue.writeTexture({texture:source},packed,{bytesPerRow:item.width*8,rowsPerImage:item.height},{width:item.width,height:item.height,depthOrArrayLayers:1});
    for(const preset of presets){
      const bloom=await createTerraTextureBloomQuality(device,item.width,item.height,source,bloomOptions,preset);
      try{
        const encoder=device.createCommandEncoder();bloom.encode(encoder);device.queue.submit([encoder.finish()]);
        const actual=await readback(device,bloom.outputTexture,item.width,item.height);
        const oracleInput=Float32Array.from(sourcePixels,(value)=>fromHalf(halfBits(value)));
        const expected=terraTextureBloomQualityCpu(oracleInput,item.width,item.height,bloomOptions,preset).composite;
        let maxError=0;
        for(let i=0;i<actual.length;i++){
          const error=Math.abs(actual[i]!-expected[i]!);maxError=Math.max(maxError,error);
          const limit=i%4===3?0.003:Math.max(0.08,Math.abs(expected[i]!)*0.012);
          if(!Number.isFinite(actual[i]!)||error>limit)throw new Error(item.name+' '+preset+' mismatch at '+i+': GPU '+actual[i]+' CPU '+expected[i]+' tolerance '+limit);
        }
        rows.push({case:item.name,preset,levels:bloom.plan.levels.length,radius:bloom.plan.radius,bytes:bloom.plan.intermediateTextureBytes,maxError});
      }finally{bloom.dispose();}
    }
    source.destroy();
  }
  status.dataset.state='pass';status.textContent='PASS · multilevel HDR bloom matches CPU oracle';
  results.textContent=JSON.stringify(rows,null,2);
  return rows;
}
window.runTerraTextureBloomQualityFixture=run;
void run().catch((error)=>{
  const status=document.querySelector<HTMLElement>('#status')!;
  status.dataset.state='fail';status.textContent='FAIL · '+(error instanceof Error?error.message:String(error));
});
