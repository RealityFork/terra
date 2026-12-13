const status = document.querySelector<HTMLElement>('#error')!;
const path = location.pathname + location.search;
try {
  await import('./terra.ts');
  const forwardError=()=>{
    if(!status.hidden && status.textContent)window.parent.postMessage({lightError:status.textContent,path},location.origin);
  };
  const errors=new MutationObserver(forwardError);
  errors.observe(status,{childList:true,attributes:true,characterData:true,subtree:true});
  forwardError();
  const canvas = document.querySelector('canvas')!;
  const report = () => {
    if (canvas.dataset.ready !== '1' && canvas.dataset.ready !== 'true') return;
    ready.disconnect();
    window.parent.postMessage({ lightReady: true, path }, location.origin);
  };
  const ready = new MutationObserver(report);
  ready.observe(canvas, { attributes: true, attributeFilter: ['data-ready'] });
  report();
} catch (error) {
  status.textContent = error instanceof Error ? error.message : String(error);
  status.hidden = false;
  window.parent.postMessage({ lightError: status.textContent, path }, location.origin);
}
export {};
