import type { View } from '../ui.ts';

/** Keep round feedback next to the playfield when controls wrap below it. */
export function gameFeedback(view: View) {
  const bar=document.createElement('div');
  bar.className='game-feedback';
  const score=view.output(), message=view.output();
  bar.append(score,message);
  view.canvas.parentElement!.after(bar);
  return {score,message};
}

/** Handle game actions only while the playfield has keyboard focus. */
export function gameKeys(canvas:HTMLCanvasElement, actions:Record<string,()=>void>) {
  const keydown=(event:KeyboardEvent)=>{
    if(event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const action=Object.hasOwn(actions,event.code)?actions[event.code]:undefined;
    if(!action)return;
    event.preventDefault();
    if(!event.repeat) action();
  };
  canvas.addEventListener('keydown',keydown);
  return ()=>canvas.removeEventListener('keydown',keydown);
}
