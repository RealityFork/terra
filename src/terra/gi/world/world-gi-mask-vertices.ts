/** Interleave a privately packed range's vec4 positions with original UV0 and
 * vertex alpha, preserving the range remap. Caller holds a source lease and
 * separately reserves input/staging/GPU/retired overlap. This function creates
 * CPU bytes only and does not transfer or mutate active scene buffers. Caller
 * must certify UV/color are from the same immutable source primitive. */
export async function packWorldGiMaskVertices(input:{
 readonly packedPositions:Float32Array;readonly sourcePositions:Float32Array;readonly vertexSourceIndices:Uint32Array;readonly usedVertexCount:number;
 readonly packedIndices:Uint32Array;readonly sourceIndices:Uint32Array;readonly firstTriangle:number;
 readonly uv0?:Float64Array;readonly requireUv0:boolean;readonly color0?:{readonly values:Float64Array;readonly components:3|4};
 readonly maxBytes:number;readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;readonly yieldTurn?:()=>Promise<void>;
}):Promise<Float32Array>{
 const fixed=(view:ArrayBufferView)=>{const b=view.buffer;if(!(b instanceof ArrayBuffer)||(b as ArrayBuffer&{resizable?:boolean}).resizable===true)throw Error('MASK source must be fixed unshared memory');
  try{new Uint8Array(b,0,0);}catch{throw Error('MASK source detached');}};
 if(!input||!(input.packedPositions instanceof Float32Array)||!(input.sourcePositions instanceof Float32Array)||
    !(input.vertexSourceIndices instanceof Uint32Array)||!(input.packedIndices instanceof Uint32Array)||!(input.sourceIndices instanceof Uint32Array)||
    !Number.isSafeInteger(input.firstTriangle)||input.firstTriangle<0||input.packedIndices.length===0||input.packedIndices.length%3!==0||
    input.firstTriangle>Math.floor(input.sourceIndices.length/3)||input.packedIndices.length>input.sourceIndices.length-input.firstTriangle*3||typeof input.requireUv0!=='boolean'||
    (input.uv0!==undefined&&!(input.uv0 instanceof Float64Array))||(input.requireUv0&&!input.uv0)||
    input.packedPositions.length%4||input.sourcePositions.length%3||(input.uv0!==undefined&&input.uv0.length!==input.sourcePositions.length/3*2)||
    input.vertexSourceIndices.length!==input.packedPositions.length/4||!input.vertexSourceIndices.length||
    !Number.isSafeInteger(input.usedVertexCount)||input.usedVertexCount<1||input.usedVertexCount>input.vertexSourceIndices.length||
    !Number.isSafeInteger(input.maxBytes)||input.maxBytes<1||input.maxBytes>128*1024*1024||typeof input.isCurrent!=='function')throw Error('invalid MASK vertex input');
 const count=input.vertexSourceIndices.length,sourceCount=input.sourcePositions.length/3,bytes=count*32;
 if(!Number.isSafeInteger(bytes)||bytes>input.maxBytes)throw Error('MASK vertex budget exceeded');
 const color=input.color0;if(color&&(!(color.values instanceof Float64Array)||(color.components!==3&&color.components!==4)||
    color.values.length!==sourceCount*color.components))throw Error('invalid MASK COLOR_0');
 const views=[input.packedPositions,input.sourcePositions,input.vertexSourceIndices,input.packedIndices,input.sourceIndices,...(input.uv0?[input.uv0]:[]),...(color?[color.values]:[])];
 const sizes=views.map(v=>v.byteLength);
 const current=()=>{if(input.signal?.aborted||!input.isCurrent())throw new DOMException('MASK source changed','AbortError');
  views.forEach((v,i)=>{fixed(v);if(v.byteLength!==sizes[i])throw Error('MASK source changed');});};
 current();const yieldTurn=input.yieldTurn??(()=>new Promise<void>(resolve=>setTimeout(resolve,0)));
 const wait=(promise:Promise<void>)=>{const signal=input.signal;if(!signal)return promise;return new Promise<void>((resolve,reject)=>{
  const stop=()=>{signal.removeEventListener('abort',stop);reject(new DOMException('MASK source changed','AbortError'));};
  if(signal.aborted){stop();void promise.catch(()=>undefined);return;}signal.addEventListener('abort',stop,{once:true});
  promise.then(()=>{signal.removeEventListener('abort',stop);resolve();},error=>{signal.removeEventListener('abort',stop);reject(error);});
 });};
 for(let start=0;start<input.packedIndices.length;start+=12288){
  current();const end=Math.min(start+12288,input.packedIndices.length);
  for(let i=start;i<end;i++){const local=input.packedIndices[i]!;if(local>=input.usedVertexCount||input.vertexSourceIndices[local]!==input.sourceIndices[input.firstTriangle*3+i])throw Error('MASK index provenance mismatch');}
  if(end<input.packedIndices.length)await wait(yieldTurn());
 }
 current();const out=new Float32Array(count*8);
 for(let start=0;start<count;start+=4096){
  current();const end=Math.min(start+4096,count);
  for(let i=start;i<end;i++){
   if(i>=input.usedVertexCount){if(input.packedPositions[i*4]!==0||input.packedPositions[i*4+1]!==0||input.packedPositions[i*4+2]!==0||input.packedPositions[i*4+3]!==0)throw Error('invalid MASK padding');out.set([0,0,0,0,0,0,1,0],i*8);continue;}
   const source=input.vertexSourceIndices[i]!;if(source>=sourceCount)throw Error('MASK vertex remap out of range');
   for(let k=0;k<3;k++){const v=input.sourcePositions[source*3+k]!;if(!Number.isFinite(v)||!Object.is(input.packedPositions[i*4+k],v))throw Error('MASK vertex provenance mismatch');}
   if(input.packedPositions[i*4+3]!==0)throw Error('invalid MASK packed position');
   const u=input.uv0?.[source*2]??0,v=input.uv0?.[source*2+1]??0,alpha=color?.components===4?color.values[source*4+3]!:1;
   if(!Number.isFinite(u)||!Number.isFinite(v)||!Number.isFinite(Math.fround(u))||!Number.isFinite(Math.fround(v))||
      !Number.isFinite(alpha)||alpha<0||alpha>1)throw Error('invalid MASK vertex attributes');
   out.set(input.packedPositions.subarray(i*4,i*4+4),i*8);out.set([u,v,alpha,0],i*8+4);
  }
  if(end<count)await wait(yieldTurn());
 }
 current();return out;
}
