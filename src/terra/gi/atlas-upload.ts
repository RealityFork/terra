import {coefficientScale,encodeSH9Layers,patchMipRect,type MipRect} from './atlas.ts';
import {packAtlasRects} from './pack.ts';
import type {Patch,SH9} from './types.ts';
/** Caller supplies every mip including its two-texel gutter, row-major.
 * Physical-boundary extension and chart-seam transfer must be resolved before
 * this step; missing values are rejected, not silently filled with light. */
export interface GiMipPixels {patchIndex:number;mip:number;pixels:readonly SH9[];}
export interface PackedGiAtlas {
 size:number;bankCount:number;coefficientScale:number;data:Uint16Array<ArrayBuffer>;
 patchInfo:Uint32Array;mipInfo:Uint32Array;
}
export function packAndEncodeAtlas(patches:readonly Patch[],inputs:readonly GiMipPixels[],options:{size?:number;maxBytes:number}):PackedGiAtlas{
 const size=options.size??1024,gutter=2;
 if(!Number.isSafeInteger(size)||size<5||!Number.isSafeInteger(options.maxBytes)||options.maxBytes<=0||
  !patches.length)throw new RangeError('invalid atlas limits');
 const byId=new Map<string,GiMipPixels>();
 for(const input of inputs){
  if(!Number.isSafeInteger(input.patchIndex)||input.patchIndex<0||input.patchIndex>=patches.length||
   !Number.isSafeInteger(input.mip)||input.mip<0)throw new RangeError('invalid mip input');
  const id=input.patchIndex+':'+input.mip;if(byId.has(id))throw Error('duplicate mip input');byId.set(id,input);
 }
 const ordered:{id:string;patchIndex:number;mip:number;rect:MipRect;pixels:readonly SH9[]}[]=[];
 let mipCount=0;
 for(let p=0;p<patches.length;p++){
  const patch=patches[p]!;
  if(patch.firstMip!==mipCount)throw Error('patch firstMip must identify its first packed mip');
  for(let m=0;m<patch.mipCount;m++){
   const id=p+':'+m,entry=byId.get(id),rect=patchMipRect(patch,m);
   if(!entry||entry.pixels.length!==(rect.width+2*gutter)*(rect.height+2*gutter))throw Error('missing mip texels or gutter');
   ordered.push({id,patchIndex:p,mip:m,rect,pixels:entry.pixels});mipCount++;
  }
 }
 if(byId.size!==ordered.length)throw Error('unexpected mip input');
 const layout=packAtlasRects(ordered.map(o=>({id:o.id,width:o.rect.width+2*gutter,height:o.rect.height+2*gutter})),size);
 const scalars=size*size*layout.bankCount*7*4,bytes=scalars*2;
 if(!Number.isSafeInteger(bytes)||bytes>options.maxBytes)throw new RangeError('GI atlas exceeds memory budget');
 function* coefficients():IterableIterator<SH9>{for(const mip of ordered)yield* mip.pixels;}
 const scale=coefficientScale(coefficients()),data=new Uint16Array(scalars);
 const patchInfo=new Uint32Array(patches.length*4),mipInfo=new Uint32Array(mipCount*8);
 for(let p=0;p<patches.length;p++){const x=patches[p]!;patchInfo.set([x.firstMip,x.mipCount,x.baseLevel,0],p*4);}
 ordered.forEach((item,index)=>{
  const placement=layout.rectangles[index]!,rect=item.rect,paddedWidth=rect.width+gutter*2,paddedHeight=rect.height+gutter*2;
  mipInfo.set([placement.bank,placement.x+gutter,placement.y+gutter,rect.width,rect.height,rect.gridMinX,rect.gridMinY,rect.globalLevel],index*8);
  for(let y=0;y<paddedHeight;y++)for(let x=0;x<paddedWidth;x++){
   const encoded=encodeSH9Layers(item.pixels[y*paddedWidth+x]!,scale);
   for(let layer=0;layer<7;layer++){
    const offset=(((placement.bank*7+layer)*size+placement.y+y)*size+placement.x+x)*4;
    data.set(encoded.subarray(layer*4,layer*4+4),offset);
   }
  }
 });
 return {size,bankCount:layout.bankCount,coefficientScale:scale,data,patchInfo,mipInfo};
}
export function uploadGiAtlas(device:GPUDevice,atlas:PackedGiAtlas):GPUTexture {
 if(!device||!Number.isSafeInteger(atlas.size)||atlas.size<1||atlas.size>device.limits.maxTextureDimension2D||
  !Number.isSafeInteger(atlas.bankCount)||atlas.bankCount<1||atlas.bankCount*7>device.limits.maxTextureArrayLayers||
  atlas.data.length!==atlas.size*atlas.size*atlas.bankCount*7*4)throw new RangeError('GI atlas exceeds device limits');
 const texture=device.createTexture({label:'Terra static GI SH atlas',size:[atlas.size,atlas.size,atlas.bankCount*7],
  format:'rgba16float',mipLevelCount:1,usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
 try{
  device.queue.writeTexture({texture},atlas.data,{bytesPerRow:atlas.size*8,rowsPerImage:atlas.size},[atlas.size,atlas.size,atlas.bankCount*7]);
  return texture;
 }catch(error){texture.destroy();throw error;}
}
