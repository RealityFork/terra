/** Internal WGSL seam for a future vertex-pulling raster pipeline.
 * Group 3 binding 2 is a read-only array of (originalTriangleId,sampleId).
 * Host must validate sorted UNIQUE IDs, disjoint per-draw ranges, source and
 * scene generation, and exact original vertex/index identity before binding.
 * Uncovered or invalid lookup returns direct-only sentinel; it never reads GI.
 * This fragment alone is not an integrated renderer or pixel-parity proof. */
export const WORLD_GI_COMPACT_LOOKUP_WGSL=/* wgsl */ `
@group(3) @binding(2) var<storage,read> terraCompactLookup:array<vec2<u32>>;
fn terraCompactSampleId(triangle:u32,first:u32,count:u32,triangleCount:u32,sampleCount:u32)->u32 {
 let sentinel=0xffffffffu;
 let size=arrayLength(&terraCompactLookup);
 if(triangle>=triangleCount||count>128u||sampleCount>128u||first>size||count>size-first){return sentinel;}
 var lo=0u;var hi=count;
 loop {
  if(lo>=hi){break;}
  let mid=lo+(hi-lo)/2u;
  let entry=terraCompactLookup[first+mid];
  if(entry.x<triangle){lo=mid+1u;}else{hi=mid;}
 }
 if(lo>=count){return sentinel;}
 let entry=terraCompactLookup[first+lo];
 if(entry.x!=triangle||entry.y>=sampleCount){return sentinel;}
 return entry.y;
}
`;

/** CPU oracle validates the entire host table before lookup. A GPU consumer
 * must run equivalent preflight once, not trust arbitrary GPU table bytes. */
export function lookupWorldGiCompactSample(entries:Uint32Array,first:number,count:number,triangle:number,triangleCount:number,sampleCount:number):number {
 const sentinel=0xffffffff;
 const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
 if(!(entries instanceof Uint32Array)||entries.length%2||!safe(first,entries.length/2)||!safe(count,128)||
    count>entries.length/2-first||!safe(triangle,0xffffffff)||!safe(triangleCount,0xffffffff)||!safe(sampleCount,128))
  throw Error('invalid compact lookup bounds');
 let last=-1;
 for(let i=first;i<first+count;i++){
  const id=entries[i*2]!,sample=entries[i*2+1]!;
  if(id<=last||id>=triangleCount||sample>=sampleCount)throw Error('invalid compact lookup entry');last=id;
 }
 if(triangle>=triangleCount)return sentinel;
 let lo=0,hi=count;
 while(lo<hi){const mid=lo+Math.floor((hi-lo)/2);if(entries[(first+mid)*2]!<triangle)lo=mid+1;else hi=mid;}
 return lo<count&&entries[(first+lo)*2]===triangle?entries[(first+lo)*2+1]!:sentinel;
}
