import type {ScreenDiffuseFrame} from '../../gi/screen/screen-diffuse-frame.ts';
import type {ScreenDiffuseAttachments} from '../../gi/screen/screen-diffuse-attachments.ts';
import type {ScreenDiffuseVisibilityAdmission} from '../../gi/screen/screen-diffuse-visibility.ts';
import type {createStaticScreenDiffuseSource,ScreenDiffuseSourceDraw} from './static-renderer-screen-diffuse-source.ts';
import type {createStaticScreenDiffuseVisibility} from './static-renderer-screen-diffuse-visibility.ts';
import type {createStaticWorldGiGpu} from './static-renderer-world-gi-gpu.ts';

/**
 * Encode the complete bounded prepass → light visibility → screen-first/world
 * bounce chain into the caller's encoder. The caller records raster next,
 * submits that encoder exactly once, and calls submitted() only on success;
 * on any failure it discards the encoder and calls cancel(). Caller owns one
 * aggregate budget, scene/attachment leases, error scopes and generation.
 */
export interface ScreenFirstEncodeInput {
 readonly encoder:GPUCommandEncoder;readonly attachments:ScreenDiffuseAttachments;readonly revision:object;
 readonly frame:ScreenDiffuseFrame;readonly admission:ScreenDiffuseVisibilityAdmission;
 readonly direction:readonly [number,number,number];readonly irradiance:readonly [number,number,number];
 readonly draws:readonly ScreenDiffuseSourceDraw[];readonly packet:Float32Array;
 readonly trace:{readonly stepLength:number;readonly thickness:number;readonly maxSteps:number};
 readonly source:Awaited<ReturnType<typeof createStaticScreenDiffuseSource>>;
 readonly visibility:Awaited<ReturnType<typeof createStaticScreenDiffuseVisibility>>;
 readonly bounce:Awaited<ReturnType<typeof createStaticWorldGiGpu>>;
}
export function encodeStaticScreenFirstFrame(input:ScreenFirstEncodeInput) {
 const tokens:Array<{submitted():void;cancel():void}>=[];
 try {
  if(input.attachments.revision!==input.revision||input.admission.sceneRevision!==input.revision||
     input.admission.sourceRevision!==input.revision||input.admission.bvhRevision!==input.revision)
   throw Error('screen-first revision mismatch');
  tokens.push(input.source.encode(input.encoder,input.attachments,input.revision,input.frame,input.direction,input.irradiance,input.draws));
  tokens.push(input.visibility.encode(input.encoder,input.attachments,input.frame,input.admission,input.direction));
  tokens.push(input.bounce.encode(input.encoder,input.direction,input.irradiance,input.packet,
   {attachments:input.attachments,revision:input.revision,frame:input.frame,...input.trace}));
  let settled=false;
  return {
   submitted(){if(settled)return;settled=true;for(const token of tokens)token.submitted();},
   cancel(){if(settled)return;settled=true;for(const token of tokens)token.cancel();},
  };
 }catch(error){for(const token of tokens)token.cancel();throw error;}
}

/**
 * Safe synchronous transaction for public wiring. Owns the encoder so a stale
 * encoded frame cannot be submitted by the caller after cancellation or retag.
 * Both current checks must cover the scene, BVH and attachment snapshot.
 */
export function submitStaticScreenFirstFrame(device:GPUDevice,input:Omit<ScreenFirstEncodeInput,'encoder'>,options:{
 readonly attachmentOwner:{begin(snapshot:ScreenDiffuseAttachments):{submitted():void;cancel():void};get(revision:object):ScreenDiffuseAttachments|null};
 readonly isCurrent:()=>boolean;readonly recordRaster:(encoder:GPUCommandEncoder)=>void;
}):void {
 if(!options.isCurrent()||options.attachmentOwner.get(input.revision)!==input.attachments)throw Error('screen-first frame stale');
 const attachmentToken=options.attachmentOwner.begin(input.attachments);
 let transaction:ReturnType<typeof encodeStaticScreenFirstFrame>|undefined,submitted=false;
 try{
  const encoder=device.createCommandEncoder({label:'Terra screen-first frame'});
  transaction=encodeStaticScreenFirstFrame({...input,encoder});
  options.recordRaster(encoder);
  if(!options.isCurrent()||options.attachmentOwner.get(input.revision)!==input.attachments)throw Error('screen-first frame stale');
  const commands=encoder.finish();
  if(!options.isCurrent()||options.attachmentOwner.get(input.revision)!==input.attachments)throw Error('screen-first frame stale');
  device.queue.submit([commands]);submitted=true;
  try{transaction.submitted();}finally{attachmentToken.submitted();}
 }catch(error){
  if(!submitted){transaction?.cancel();attachmentToken.cancel();}
  throw error;
 }
}
