/**
 * Capture synchronous WebGPU setup errors without retaining a device-global
 * error scope across an event-loop turn. This is not a lock for other owners.
 * Async pipeline creation must be awaited outside this helper.
 */
export async function screenScopedSetup<T>(device:GPUDevice,operation:()=>T,raceDeviceLoss:<V>(p:Promise<V>)=>Promise<V>):Promise<T> {
 let count=0,value:T|undefined,failed:unknown;
 try{
  device.pushErrorScope('validation');count++;
  device.pushErrorScope('out-of-memory');count++;
  value=operation();
 }catch(error){failed=error;}
 const requests:Promise<GPUError|null>[]=[];
 while(count){count--;try{requests.push(device.popErrorScope());}catch(error){failed??=error;}}
 const settled=await raceDeviceLoss(Promise.allSettled(requests));
 for(const result of settled)if(result.status==='rejected')failed??=result.reason;else if(result.value)failed??=result.value;
 if(failed)throw failed;
 return value as T;
}
