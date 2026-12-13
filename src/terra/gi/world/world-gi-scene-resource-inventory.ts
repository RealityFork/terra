import type {WorldGiResourceCharge} from './world-gi-resource-ledger.ts';

/** The caller supplies an authoritative, exhaustive inventory held under its
 * scene lease. This function checks listed payloads; it cannot prove the list
 * is complete or measure JS heap, decoder internals, driver padding or VRAM.
 * Unknown CPU/image/transient overhead must have independent conservative
 * bounds; never infer a zero bound from an absent list. */
export function measureWorldGiSceneResourceInventory(input:{
 readonly inventoryComplete:true;
 readonly cpuBuffers:readonly ArrayBuffer[];
 readonly gpuBuffers:readonly GPUBuffer[];
 readonly gpuTextures:readonly GPUTexture[];
 readonly cpuOtherUpperBytes:number;
 readonly decodedImageUpperBytes:number;
 readonly transientUpperBytes:number;
 readonly maxEntries:number;
}):Readonly<WorldGiResourceCharge>{
 const safe=(n:number)=>Number.isSafeInteger(n)&&n>=0;
 if(!input||input.inventoryComplete!==true||!Array.isArray(input.cpuBuffers)||!Array.isArray(input.gpuBuffers)||!Array.isArray(input.gpuTextures)||
    !safe(input.maxEntries)||input.maxEntries<1||input.maxEntries>100000||
    input.cpuBuffers.length+input.gpuBuffers.length+input.gpuTextures.length>input.maxEntries||
    !safe(input.cpuOtherUpperBytes)||!safe(input.decodedImageUpperBytes)||!safe(input.transientUpperBytes))
  throw Error('incomplete or invalid scene resource inventory');
 let cpuBytes=input.cpuOtherUpperBytes,gpuBufferBytes=0,gpuTextureBytes=0;
 const cpuSeen=new Set<ArrayBuffer>(),bufferSeen=new Set<GPUBuffer>(),textureSeen=new Set<GPUTexture>();
 for(const buffer of input.cpuBuffers){
  if(!(buffer instanceof ArrayBuffer)||(buffer as ArrayBuffer&{resizable?:boolean}).resizable===true)throw Error('CPU buffer must be fixed and unshared');
  try{new Uint8Array(buffer,0,0);}catch{throw Error('CPU buffer detached');}
  if(!cpuSeen.has(buffer)){cpuSeen.add(buffer);cpuBytes+=buffer.byteLength;}
 }
 for(const buffer of input.gpuBuffers){
  if(!buffer||!safe(buffer.size)||buffer.size<1||!safe(buffer.usage)||buffer.usage<1)throw Error('invalid GPU buffer inventory');
  if(!bufferSeen.has(buffer)){bufferSeen.add(buffer);gpuBufferBytes+=buffer.size;}
 }
 for(const texture of input.gpuTextures){
  if(!texture)throw Error('invalid GPU texture inventory');
  if(textureSeen.has(texture))continue;textureSeen.add(texture);
  const {width,height,depthOrArrayLayers:layers,mipLevelCount:mips,sampleCount,dimension,format,usage}=texture;
  const bpp=({rgba8unorm:4,'rgba8unorm-srgb':4,bgra8unorm:4,'bgra8unorm-srgb':4,rgba16float:8} as Record<string,number>)[format];
  if(!bpp||dimension!=='2d'||!safe(width)||!safe(height)||!safe(layers)||!safe(mips)||
     width<1||height<1||width>32768||height>32768||layers<1||layers>2048||mips<1||mips>Math.floor(Math.log2(Math.max(width,height)))+1||
     sampleCount!==1||!safe(usage)||usage<1)throw Error('unsupported or unknown GPU texture inventory');
  let w=width,h=height;
  for(let i=0;i<mips;i++){gpuTextureBytes+=w*h*layers*bpp;w=Math.max(1,Math.floor(w/2));h=Math.max(1,Math.floor(h/2));}
 }
 const charge={cpuBytes,gpuBufferBytes,gpuTextureBytes,decodedImageBytes:input.decodedImageUpperBytes,transientBytes:input.transientUpperBytes};
 if(Object.values(charge).some(n=>!safe(n))||!safe(Object.values(charge).reduce((a,b)=>a+b,0)))throw Error('scene resource inventory overflow');
 return Object.freeze(charge);
}
