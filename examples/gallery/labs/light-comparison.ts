import type { View } from './ui.ts';

/** Keep one direct-light frame and reveal the live GI frame at the same camera pose. */
export function createLightComparison(view: View) {
  const {canvas,overlay}=view;
  const layer=document.createElement('div');
  layer.className='gi-comparison';
  layer.hidden=true;
  const direct=document.createElement('canvas');
  const divider=document.createElement('span');
  divider.className='gi-divider';
  const labels=['Direct','Direct + GI'].map(text=>{
    const label=document.createElement('span');
    label.textContent=text;
    return label;
  });
  layer.append(direct,divider,...labels);
  overlay.append(layer);
  const range=view.range('Comparison divider (%)',0,100,50,1);
  const control=range.closest('label')!;
  control.hidden=true;

  function move() {
    layer.style.setProperty('--divider',range.value+'%');
    labels[0]!.hidden=range.valueAsNumber<12;
    labels[1]!.hidden=range.valueAsNumber>86;
  }
  range.addEventListener('input',move);
  move();
  function drag(clientX:number) {
    const box=canvas.getBoundingClientRect();
    range.value=String(Math.round(100*(clientX-box.left)/Math.max(1,box.width)));
    range.dispatchEvent(new Event('input'));
  }
  return {
    setEnabled(enabled:boolean) {
      control.hidden=!enabled;
      layer.hidden=!enabled;
      canvas.classList.toggle('wipe-active',enabled);
      if(!enabled)direct.width=direct.height=1;
    },
    capture() {
      if(direct.width!==canvas.width || direct.height!==canvas.height){
        direct.width=canvas.width;direct.height=canvas.height;
      }
      direct.getContext('2d',{alpha:false})!.drawImage(canvas,0,0);
    },
    drag,
    dispose(){layer.remove();control.remove();canvas.classList.remove('wipe-active');},
  };
}
