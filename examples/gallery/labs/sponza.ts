import { loadSponza } from './sponza-package.ts';
import { createLightComparison } from './light-comparison.ts';
import { addViewpointLink, readViewpoint, writeViewpoint } from './viewpoint.ts';
import { camera, frame, renderer, size, type V3 } from './common.ts';
import type { View } from './ui.ts';

const MiB = 1024 ** 2;
const azimuth = -125 * Math.PI / 180;
const elevation = 60 * Math.PI / 180;
const sun = {
  direction: [Math.cos(elevation) * Math.sin(azimuth), Math.sin(elevation), Math.cos(elevation) * Math.cos(azimuth)],
  radiance: [8.96, 8.12, 6.86],
} as const;
const views = [
  { position: [-4.85, 4.99, 3.14], yaw: -0.494, pitch: -0.05 },
  { position: [1.2, 4.99, 3.64], yaw: -0.105, pitch: -0.075 },
] as const;

export async function mountSponza(view: View) {
  const { canvas } = view;
  const modes = view.choice('Lighting', ['Direct + GI', 'Direct only', 'Diffuse GI only', 'Split · direct / GI']);
  const vantage = view.choice('Viewpoint', ['Upper corridor', 'Atrium']);
  const exposure = view.range('Exposure', 0.7, 5, 3, 0.05);
  const params=new URLSearchParams(location.search);
  const saved=readViewpoint(params.get('pose'));
  const lighting=params.get('lighting');
  if(lighting && [...modes.options].some(option=>option.value===lighting))modes.value=lighting;
  const ev=Number(params.get('exposure'));
  if(params.get('exposure')?.trim() && Number.isFinite(ev)){
    exposure.value=String(ev);
    exposure.dispatchEvent(new Event('input'));
  }
  const controller = new AbortController();
  const signal = controller.signal;
  window.addEventListener('pagehide', () => controller.abort(), { once: true });
  [modes, vantage, exposure].forEach(control => { control.disabled = true; });
  view.hint('Look under the gallery arches. Toggle direct / direct + GI to inspect the shaded stone at the same exposure. WASD to move, drag to look.', {
    text: 'Model and license',
    href: 'https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza',
  });
  view.progress('Loading Sponza', 0);
  const pkg = await loadSponza(signal, fraction => view.progress('Loading Sponza', .26 * fraction))
    .catch(error => {
      controller.abort();
      throw error;
    });
  const render = await renderer(canvas, {
    directionalShadow: { mapSize: 2048, maxCasterBytes: 64*MiB, comparisonFilter: 'linear', bakedSurfaceGi: true },
    maxInputBytes: 256*MiB, maxPendingInputBytes: 256*MiB, maxSceneCpuBytes: 512*MiB, maxSceneGpuBytes: 512*MiB,
    maxSceneTextureBytes: 512*MiB, maxSceneImageBytes: 32*MiB,
  });
  try {
    const resourceLimit = pkg.resources.reduce((sum, item) => sum + item.blob.size, 16*MiB);
    await render.setSceneFromGltf(pkg.gltf, pkg.resources, {
      gltfPath: pkg.gltfPath, maxGltfFileBytes: 16*MiB, maxResourceFileBytes: 64*MiB,
      maxTotalResourceBytes: resourceLimit, maxWorkspaceBytes: 1024*MiB,
      bakedSurfaceGi: { ...sun, skylight: [3.8, 4.5, 5.6], signal,
        onProgress(message) {
          const count = message.match(/([\d\u00a0\u202f]+) \/ ([\d\u00a0\u202f]+)/);
          const parseCount = (value: string) => Number(value.replace(/[^0-9]/g, ''));
          const work = count ? parseCount(count[1]!) / parseCount(count[2]!) : 0;
          view.progress('Baking global illumination', 0.30 + 0.69 * work);
        },
        receiverRefinement: { maxEdge: 0.8, include: primitive => primitive.primitiveIndex < 100 },
      },
    });
    await render.setHdrExposure(exposure.valueAsNumber);
    view.progress('Preparing the first frame', 1);
    signal.throwIfAborted();
  } catch (error) {
    await render.dispose();
    throw error;
  }
  [modes, vantage, exposure].forEach(control => { control.disabled = false; });
  const comparison=createLightComparison(view);
  const split=()=>modes.selectedIndex===3;
  const updateComparison=()=>comparison.setEnabled(split());
  modes.addEventListener('change',updateComparison);
  updateComparison();
  view.button('Compare direct / direct + GI', () => {
    modes.selectedIndex = modes.selectedIndex === 0 ? 1 : 0;
    updateComparison();
  });
  let position: [number, number, number] = [...views[0].position];
  let yaw: number = views[0].yaw, pitch: number = views[0].pitch;
  if(saved){
    position=[...saved.eye];yaw=saved.yaw;pitch=saved.pitch;
    vantage.add(new Option('Saved viewpoint'));
    vantage.value='Saved viewpoint';
  }
  addViewpointLink(view,url=>{
    url.searchParams.set('pose',writeViewpoint({eye:position,yaw,pitch}));
    url.searchParams.set('exposure',exposure.value);
    url.searchParams.set('lighting',modes.value);
  });
  vantage.addEventListener('change', () => {
    const pose = views[vantage.selectedIndex] ?? {position:saved!.eye,yaw:saved!.yaw,pitch:saved!.pitch};
    position = [...pose.position];
    yaw = pose.yaw; pitch = pose.pitch;
  });
  const keys = new Set<string>();
  let pointer: { id: number; x: number; y: number } | undefined;
  canvas.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    canvas.focus(); canvas.setPointerCapture(event.pointerId);
    pointer = { id: event.pointerId, x: event.clientX, y: event.clientY };
    if(split()) comparison.drag(event.clientX);
  });
  canvas.addEventListener('pointermove', event => {
    if (pointer?.id !== event.pointerId) return;
    if(split()){ comparison.drag(event.clientX); return; }
    yaw += (event.clientX - pointer.x) * 0.004;
    pitch = Math.max(-1.4, Math.min(1.4, pitch - (event.clientY - pointer.y) * 0.004));
    pointer.x = event.clientX; pointer.y = event.clientY;
  });
  canvas.addEventListener('lostpointercapture', () => { pointer = undefined; });
  canvas.addEventListener('keydown', event => {
    if (!['KeyW', 'KeyA', 'KeyS', 'KeyD'].includes(event.code)) return;
    keys.add(event.code); event.preventDefault();
  });
  canvas.addEventListener('keyup', event => keys.delete(event.code));
  canvas.addEventListener('blur', () => keys.clear());
  let applied = exposure.valueAsNumber;
  let previous = '';
  view.run(async (_time, dt) => {
    const resize = size(canvas, render, 1.12);
    if (resize) await resize;
    const forward = Number(keys.has('KeyW')) - Number(keys.has('KeyS'));
    const across = Number(keys.has('KeyD')) - Number(keys.has('KeyA'));
    const stride = (split()?0:dt) * 2.15 / Math.max(1, Math.hypot(forward, across));
    position[0] += (Math.cos(yaw)*forward - Math.sin(yaw)*across) * stride;
    position[2] += (Math.sin(yaw)*forward + Math.cos(yaw)*across) * stride;
    const key = [canvas.width, canvas.height, ...position, yaw, pitch, modes.selectedIndex, exposure.value].join('/');
    if (key === previous) return;
    if (applied !== exposure.valueAsNumber) {
      applied = exposure.valueAsNumber; await render.setHdrExposure(applied);
    }
    const to: V3 = [position[0]+Math.cos(yaw)*Math.cos(pitch), position[1]+Math.sin(pitch), position[2]+Math.sin(yaw)*Math.cos(pitch)];
    const pose=camera(position,to,canvas.width/canvas.height,.94,1000);
    async function draw(mode:'indirect'|'full'|undefined){
      const result=await render.renderWithDirectionalShadow(frame(pose,mode==='indirect'?[0,0,0]:[1.1,1.65,2.4]),
        sun,{bakedSurfaceGi:mode});
      if(result.mode!=='shadow')throw new Error(result.reason??'Sponza shadow pass unavailable');
    }
    if(split()){
      await draw(undefined);
      comparison.capture();
      await draw('full');
    } else await draw(modes.selectedIndex===2?'indirect':modes.selectedIndex===0?'full':undefined);
    previous = key;
  }, () => { comparison.dispose(); controller.abort(); void render.dispose(); });
}
