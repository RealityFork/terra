export type WorldGiReasonReport=Readonly<{
 frameId:number; primary:number; shadow:number; other:number;
 counts:Readonly<Record<string,number>>;
 examples:readonly Readonly<{sample:number;phase:'primary'|'shadow'|'other';reason:number;range:number|null;detail:number|null;ids:readonly number[];origin:readonly number[];direction:readonly number[]}>[];
}>;
/** Decode sampled diagnostic-only 112-byte primary and shadow state arrays.
 * Output status is authoritative; counters are unavailable for unsampled frames. */
export function summarizeWorldGiReasons(frameId:number,status:Float32Array,buffer:ArrayBuffer,count:number):WorldGiReasonReport {
 if(!Number.isSafeInteger(frameId)||frameId<1||!Number.isSafeInteger(count)||count<1||count>128||
    status.length!==count*4||buffer.byteLength!==count*224)throw Error('invalid world GI reason sample');
 const u=new Uint32Array(buffer),f=new Float32Array(buffer),counts:Record<string,number>={};
 let primary=0,shadow=0,other=0;const examples:Array<WorldGiReasonReport['examples'][number]>=[];
 for(let i=0;i<count;i++){
  if(status[i*4+3]===0||status[i*4+3]===1)continue;
  const a=i*28,b=count*28+i*28;
  const phase=u[a+2]===2?'primary':u[b+2]===2?'shadow':'other';
  const base=phase==='primary'?a:b;
  if(phase==='primary')primary++;else if(phase==='shadow')shadow++;else other++;
  const reason=phase==='other'?0:u[base+9]!,range=phase==='other'?null:u[base+10]!,detail=phase==='other'?null:u[base+11]!;
  const key=phase+':'+reason;counts[key]=(counts[key]??0)+1;
  if(examples.length<8)examples.push(Object.freeze({sample:i,phase,reason,range,detail,
   ids:Object.freeze(Array.from(u.subarray(base+4,base+8))),origin:Object.freeze(Array.from(f.subarray(base+20,base+24))),
   direction:Object.freeze(Array.from(f.subarray(base+24,base+28)))}));
 }
 return Object.freeze({frameId,primary,shadow,other,counts:Object.freeze(counts),examples:Object.freeze(examples)});
}
