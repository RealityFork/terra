/** True means reproject only; changed lighting always starts a fresh world trace. */
export function reuseWorldGiFrame(interval:number,sequence:number,previousLighting:string|undefined,currentLighting:string):boolean {
 if(!Number.isSafeInteger(interval)||interval<1||interval>16||!Number.isSafeInteger(sequence)||sequence<0||
    typeof currentLighting!=='string'||(previousLighting!==undefined&&typeof previousLighting!=='string'))
  throw new RangeError('invalid world GI update schedule');
 return interval>1&&sequence%interval!==0&&previousLighting===currentLighting;
}
