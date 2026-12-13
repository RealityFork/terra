const speed=3.4;
const period=14/speed;
export const foxSpeed=3.3;
export const cartX=(time:number)=>((time*speed+7)%14)-7;

/** First time after the call at which both bodies occupy the crossing, in seconds. */
export function firstContact(callTime:number, laneX:number):number | undefined {
  const enterTrack=(3-.90)/foxSpeed, leaveTrack=(3+.90)/foxSpeed;
  // At time zero the wagon is at x = 0. Its swept interval repeats each lap.
  const wagonEnter=(laneX-1.28)/speed, wagonLeave=(laneX+1.28)/speed;
  const lap=Math.ceil((callTime+enterTrack-wagonLeave)/period);
  const start=Math.max(enterTrack,wagonEnter+lap*period-callTime);
  const end=Math.min(leaveTrack,wagonLeave+lap*period-callTime);
  if(start<=end)return start;
}
