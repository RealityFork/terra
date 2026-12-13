import type {WorldGiResourceCharge,WorldGiResourceLease} from '../world-gi-resource-ledger.ts';

/** Logical load reservations; this does not bound JS heap, decoder internals or
 * driver memory. The caller must supply and justify every additional upper
 * bound, reserve before each allocation and retain leases until real release.
 * In particular BIN views share the original GLB allocation, while any copy,
 * retained document, descriptors, transient decode and optional renderer
 * owners need their own charge. Unknown bounds must not be passed as zero. */
export interface WorldGiLoaderReservationInput {
 readonly boundsCertified:true;
 readonly sourceBytes:number;
 readonly jsonBytes:number;
 readonly retainedDocumentUpperBytes:number;
 readonly sceneCpuUpperBytes:number;
 readonly decodedPixelsUpper:number;
 readonly decodeWorkspaceUpperBytes:number;
 readonly sceneGpuBufferUpperBytes:number;
 readonly sceneGpuTextureUpperBytes:number;
 readonly transientUpperBytes:number;
}
type Ledger={reserve(owner:object,charge:WorldGiResourceCharge,provenance:string,phase?:'candidate'):WorldGiResourceLease};
const safe=(n:number)=>Number.isSafeInteger(n)&&n>=0;
const charge=(cpuBytes:number,gpuBufferBytes:number,gpuTextureBytes:number,decodedImageBytes:number,transientBytes:number):WorldGiResourceCharge=>
 ({cpuBytes,gpuBufferBytes,gpuTextureBytes,decodedImageBytes,transientBytes});

/** Metadata-only atomic reservation for all candidate phases. This API is
 * deliberately not an assertion that estimates are complete. Caller must
 * certify bounds and include active/retired scene and renderer owners in the
 * same ledger. Release methods are called only after the corresponding real
 * resource is gone; candidate GPU release requires fence or device loss. */
function reserveLoader(ledger:Ledger,input:WorldGiLoaderReservationInput,sourceLease?:WorldGiResourceLease){
 if(!ledger||typeof ledger.reserve!=='function'||!input||
    input.boundsCertified!==true||![input.sourceBytes,input.jsonBytes,input.retainedDocumentUpperBytes,input.sceneCpuUpperBytes,
     input.decodedPixelsUpper,input.decodeWorkspaceUpperBytes,input.sceneGpuBufferUpperBytes,input.sceneGpuTextureUpperBytes,input.transientUpperBytes].every(safe)||
    input.sourceBytes<1||input.jsonBytes<1||input.jsonBytes>input.sourceBytes||
    !safe(input.jsonBytes*2)||input.retainedDocumentUpperBytes<input.jsonBytes*2||
    !safe(input.decodedPixelsUpper*4))throw Error('invalid or incomplete loader bounds');
 const candidateCpu=input.retainedDocumentUpperBytes+input.sceneCpuUpperBytes;
 const transient=input.decodeWorkspaceUpperBytes+input.transientUpperBytes;
 if(!safe(candidateCpu)||!safe(transient))throw Error('loader bounds overflow');
 const leases:WorldGiResourceLease[]=[];
 try{
  if(sourceLease&&(sourceLease.phase!=='candidate'||sourceLease.charge.cpuBytes!==input.sourceBytes||sourceLease.charge.gpuBufferBytes!==0||sourceLease.charge.gpuTextureBytes!==0||sourceLease.charge.decodedImageBytes!==0||sourceLease.charge.transientBytes!==0))throw Error('invalid loader source lease');
  const source=sourceLease??ledger.reserve({},charge(input.sourceBytes,0,0,0,0),'GLB source');
  leases.push(source);
  const temporary=ledger.reserve({},charge(0,0,0,input.decodedPixelsUpper*4,transient),'loader decoded and workspace');
  leases.push(temporary);
  const scene=ledger.reserve({},charge(candidateCpu,input.sceneGpuBufferUpperBytes,input.sceneGpuTextureUpperBytes,0,0),'scene candidate');
  leases.push(scene);
  let activated=false,retired=false,released=false;
  return Object.freeze({
   releaseSource(){source.release();},
   releaseTemporary(){temporary.release();},
   activate(){if(released||retired||activated)throw Error('invalid loader transition');scene.setPhase('active');activated=true;},
   retire(){if(released||retired)throw Error('invalid loader transition');scene.setPhase('retired');retired=true;},
   releaseSceneAfterRetirement(){if(!retired||released)throw Error('loader scene is not retired');released=true;scene.release();},
   /** Rollback only after any candidate GPU work is retired or lost. */
   rollbackAfterRetirement(){if(released)throw Error('loader scene already released');if(!retired){scene.setPhase('retired');retired=true;}released=true;scene.release();source.release();temporary.release();},
  });
 }catch(error){for(const lease of leases)lease.release();throw error;}
}

export function reserveWorldGiLoaderAdmission(ledger:Ledger,input:WorldGiLoaderReservationInput){
 return reserveLoader(ledger,input);
}

/** Reserve local glTF conversion before allocation. finish() is called only
 * after conversion scratch is released, while the resulting GLB stays live.
 * Source is reserved before releasing conversion, then handed to the loader;
 * on any failure the caller must discard its GLB and conversion allocations. */
export function reserveWorldGiLoaderConversion(ledger:Ledger,workspaceBytes:number){
 if(!ledger||typeof ledger.reserve!=='function'||!safe(workspaceBytes)||!workspaceBytes)throw Error('invalid conversion workspace');
 const conversion=ledger.reserve({},charge(0,0,0,0,workspaceBytes),'local glTF conversion');
 let done=false;
 return Object.freeze({
  finish(input:WorldGiLoaderReservationInput){
   if(done)throw Error('conversion already finished');done=true;
   let source:WorldGiResourceLease|undefined;
   try{
    if(!input||!safe(input.sourceBytes)||!input.sourceBytes)throw Error('invalid conversion source');
    source=ledger.reserve({},charge(input.sourceBytes,0,0,0,0),'GLB source');
    conversion.release();
    return reserveLoader(ledger,input,source);
   }catch(error){source?.release();conversion.release();throw error;}
  },
  abort(){if(!done){done=true;conversion.release();}},
 });
}
