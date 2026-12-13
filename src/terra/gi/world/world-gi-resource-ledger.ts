/** Logical reservations, not physical JS heap, image-decoder or driver usage.
 * Callers must provide independently justified upper bounds and keep every live
 * scene, candidate, retirement, borrowed resource and temporary allocation
 * represented. Shared allocations must have one unambiguous owner; otherwise
 * conservatively charge each owner. Releasing GPU or image charges is legal
 * only after their actual lifetime ends (fence or device loss for GPU). */
export interface WorldGiResourceCharge {
 readonly cpuBytes:number;
 readonly gpuBufferBytes:number;
 readonly gpuTextureBytes:number;
 readonly decodedImageBytes:number;
 readonly transientBytes:number;
}
export type WorldGiResourcePhase='candidate'|'active'|'retired';
export interface WorldGiResourceLease {
 readonly owner:object;
 readonly charge:Readonly<WorldGiResourceCharge>;
 readonly provenance:string;
 readonly phase:WorldGiResourcePhase;
 setPhase(phase:WorldGiResourcePhase):void;
 release():void;
}
const fields=['cpuBytes','gpuBufferBytes','gpuTextureBytes','decodedImageBytes','transientBytes'] as const;
const safe=(n:number)=>Number.isSafeInteger(n)&&n>=0;
const zero=():WorldGiResourceCharge=>({cpuBytes:0,gpuBufferBytes:0,gpuTextureBytes:0,decodedImageBytes:0,transientBytes:0});

/** Atomic metadata-only admission. No GPU allocation or source inspection.
 * Do not substitute this ledger for conservative scene reservations until
 * every category and concurrent lifetime is connected to a verified producer. */
export function createWorldGiResourceLedger(maxBytes:number,maxOwners=4096){
 if(!safe(maxBytes)||maxBytes<1||maxBytes>10*1024**3||!safe(maxOwners)||maxOwners<1||maxOwners>65536)
  throw Error('invalid world GI resource budget');
 const entries=new Map<object,WorldGiResourceLease>();let totalBytes=0;
 return Object.freeze({
  reserve(owner:object,charge:WorldGiResourceCharge,provenance:string,phase:WorldGiResourcePhase='candidate'):WorldGiResourceLease{
   if(!owner||(typeof owner!=='object'&&typeof owner!=='function')||entries.has(owner)||entries.size>=maxOwners||
      !charge||typeof provenance!=='string'||!provenance.trim()||provenance.length>256||
      (phase!=='candidate'&&phase!=='active'&&phase!=='retired'))throw Error('invalid or duplicate world GI resource owner');
   let amount=0;const copied=zero() as {-readonly [K in keyof WorldGiResourceCharge]:number};
   for(const key of fields){const value=charge[key];if(!safe(value))throw Error('invalid world GI resource charge');copied[key]=value;amount+=value;}
   if(!safe(amount)||!safe(totalBytes+amount)||totalBytes+amount>maxBytes)throw Error('world GI aggregate resource budget exceeded');
   const fixed=Object.freeze(copied);let current=phase,released=false;
   const lease:WorldGiResourceLease=Object.freeze({owner,charge:fixed,provenance,
    get phase(){return current;},
    setPhase(next:WorldGiResourcePhase){
     if(released||!((current==='candidate'&&(next==='active'||next==='retired'))||(current==='active'&&next==='retired')||next===current))
      throw Error('invalid world GI resource phase transition');
     current=next;
    },
    release(){if(released)return;released=true;entries.delete(owner);totalBytes-=amount;}
   });
   entries.set(owner,lease);totalBytes+=amount;return lease;
  },
  snapshot(){
   const categories=zero() as {-readonly [K in keyof WorldGiResourceCharge]:number};
   const phases={candidate:0,active:0,retired:0};
   for(const entry of entries.values()){for(const key of fields)categories[key]+=entry.charge[key];phases[entry.phase]++;}
   return Object.freeze({maxBytes,maxOwners,totalBytes,ownerCount:entries.size,categories:Object.freeze(categories),phases:Object.freeze(phases)});
  },
 });
}
