/** Abort the operation before racing device loss, so its loss waiter is detached
 * even if the original operation never settles. Late rejection is observed. */
export function raceAbortThenLoss<T>(operation:Promise<T>,signal:AbortSignal,raceLoss:<V>(p:Promise<V>)=>Promise<V>):Promise<T>{
 const abortable=new Promise<T>((resolve,reject)=>{
  const abort=()=>{signal.removeEventListener('abort',abort);reject(new DOMException('World GI scene changed','AbortError'));};
  if(signal.aborted){void operation.catch(()=>undefined);abort();return;}
  signal.addEventListener('abort',abort,{once:true});
  void operation.then(value=>{signal.removeEventListener('abort',abort);resolve(value);},error=>{signal.removeEventListener('abort',abort);reject(error);});
 });
 return raceLoss(abortable);
}
