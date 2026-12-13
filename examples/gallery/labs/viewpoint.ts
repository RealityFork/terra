import type { V3 } from './common.ts';
import type { View } from './ui.ts';

export interface Viewpoint { eye: V3; yaw: number; pitch: number; }

export function readViewpoint(value: string | null): Viewpoint | undefined {
  if (!value) return;
  const parts=value.split(',');
  if (parts.length!==5 || parts.some(part=>!part.trim())) return;
  const [x,y,z,yaw,pitch]=parts.map(Number);
  if (![x,y,z,yaw,pitch].every(Number.isFinite) || Math.max(Math.abs(x!),Math.abs(y!),Math.abs(z!))>1e6 ||
      Math.abs(pitch!)>Math.PI/2) return;
  return {eye:[x!,y!,z!],yaw:yaw!,pitch:pitch!};
}

export function writeViewpoint({eye,yaw,pitch}: Viewpoint) {
  return [...eye.map(value=>value.toFixed(3)),yaw.toFixed(6),pitch.toFixed(6)].join(',');
}

/** Update the address on request. Provide selectable text if copying is unavailable. */
export function addViewpointLink(view: View, capture: (url: URL)=>void) {
  const field=document.createElement('input');
  field.type='url';field.readOnly=true;field.hidden=true;
  field.setAttribute('aria-label','Saved viewpoint URL');
  const status=document.createElement('span');
  status.setAttribute('role','status');
  const button=view.button('Copy viewpoint link',async ()=>{
    const url=new URL(location.href);
    capture(url);
    history.replaceState(null,'',url);
    field.value=url.href;
    try {
      await navigator.clipboard.writeText(url.href);
      field.hidden=true;
      status.textContent='Viewpoint link copied.';
    } catch {
      field.hidden=false;field.select();
      status.textContent='Viewpoint saved in the address bar. Copy the selected link.';
    }
  });
  button.after(field,status);
}
