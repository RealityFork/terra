import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { programmaticGiSample } from './support/terra/fixtures/programmatic-gi-sample.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (!bitmap.width || !bitmap.height || bitmap.width !== canvas.width || bitmap.height !== canvas.height) throw new Error('Invalid capture dimensions');
    const scratch = document.createElement('canvas'); scratch.width = bitmap.width; scratch.height = bitmap.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas readback unavailable');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(Math.floor(bitmap.width / 2), Math.floor(bitmap.height / 2), 1, 1).data;
  } finally { bitmap.close(); }
}

const linear = (value: number) => {
  const encoded = value / 255;
  return encoded <= 0.04045 ? encoded / 12.92 : Math.pow((encoded + 0.055) / 1.055, 2.4);
};
button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined;
    let status = 'fail', message = '', cleanupPending = false;
    const errors: string[] = [], operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [];
    const deadline = performance.now() + 60_000;
    const wait = async <T>(start: () => Promise<T>, label: string, ms = deadline - performance.now()): Promise<T> => {
      if (ms <= 0) throw new Error(label + ' deadline expired');
      const operation = start(); operations.add(operation);
      void operation.then(() => operations.delete(operation), () => operations.delete(operation));
      let timer = 0;
      try { return await Promise.race([operation, new Promise<never>((_, reject) => {
        timer = window.setTimeout(() => reject(new Error(label + ' timed out')), ms);
      })]); } finally { clearTimeout(timer); }
    };
    try {
      if (!navigator.gpu) { status = 'skip'; message = 'WebGPU unavailable'; return; }
      if (!await wait(() => navigator.gpu.requestAdapter(), 'adapter')) { status = 'skip'; message = 'No WebGPU adapter'; return; }
      const opening = createTerraStaticGlbRenderer(canvas, { directLighting: 'bounded', patchGi: { radius: 6, minNormalDot: -1, historyWeight: 0 } });
      try { renderer = await wait(() => opening, 'renderer setup'); }
      catch (error) {
        retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined));
        throw error;
      }
      const owned = renderer;
      owned.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
      void owned.device.lost.then(info => errors.push('device lost: ' + info.reason + ' ' + info.message));
      await wait(() => owned.setProgrammaticScene(programmaticGiSample()), 'programmatic scene setup');
      if (owned.patchGiStatus.state !== 'ready' || owned.patchGiStatus.patchCount !== 4)
        throw new Error('Expected real four-patch GI: ' + JSON.stringify(owned.patchGiStatus));
      const frame = { viewProjectionMatrix: new Float32Array([0.45,0,0,0, 0,0.45,0,0, 0,0,-0.1,0, 0,0,0.5,1]), cameraPosition: [0,0,5] as const };
      const sh = new Float32Array(27); sh[0] = sh[1] = sh[2] = 2 * Math.sqrt(Math.PI) * 0.12;
      const nearLight = [{ kind: 'point' as const, light: { position: [1.5,0,1] as const, intensity: [2,2,2] as const } }];
      const movedLight = [{ kind: 'point' as const, light: { position: [1.5,0,5] as const, intensity: [2,2,2] as const } }];
      const draw = async (environment: boolean, gi: boolean, lights: typeof nearLight | typeof movedLight) => {
        await wait(() => owned.setDiffuseEnvironmentSH(environment ? sh : null), 'environment update');
        if (gi) await wait(() => owned.renderWithPatchGi(frame, { directLights: lights }), 'GI frame');
        else owned.render(frame, { directLights: lights });
        await wait(() => owned.device.queue.onSubmittedWorkDone(), 'GPU fence');
        const rgba = await wait(capture, 'canvas capture');
        if (rgba[3] !== 255) throw new Error('Invalid alpha');
        if ([...rgba.slice(0, 3)].some(value => value >= 250)) throw new Error('Center pixel is clipped: ' + Array.from(rgba));
        return Array.from(rgba.slice(0, 3), linear);
      };
      const offDirect = await draw(false, false, []), offGi = await draw(false, true, []);
      const shDirect = await draw(true, false, []), shGi = await draw(true, true, []);
      const nearDirect = await draw(false, false, nearLight), nearGi = await draw(false, true, nearLight);
      const movedDirect = await draw(false, false, movedLight), movedGi = await draw(false, true, movedLight);
      const bothDirect = await draw(true, false, nearLight), bothGi = await draw(true, true, nearLight);
      const bothMovedDirect = await draw(true, false, movedLight), bothMovedGi = await draw(true, true, movedLight);
      const diff = (a: number[], b: number[]) => a.map((v,i) => v - b[i]!);
      const nearBounce = diff(nearGi, nearDirect), movedBounce = diff(movedGi, movedDirect);
      const bothBounce = diff(bothGi, bothDirect), bothMovedBounce = diff(bothMovedGi, bothMovedDirect);
      const results = { offDirect, offGi, shDirect, shGi, nearDirect, nearGi, movedDirect, movedGi, bothDirect, bothGi, bothMovedDirect, bothMovedGi, nearBounce, movedBounce, bothBounce, bothMovedBounce };
      const near = (a: number[], b: number[], tolerance: number) => a.every((v,i) => Math.abs(v-b[i]!) <= tolerance);
      if (!near(offDirect, offGi, 0.015) || offGi.some(v => v > 0.015))
        throw new Error('No-light/no-SH GI must remain dark: ' + JSON.stringify(results));
      if (shDirect.some((v,i) => v - offDirect[i]! < 0.03) || !near(shDirect, shGi, 0.015))
        throw new Error('SH-only must light receiver without an added bounce: ' + JSON.stringify(results));
      if (Math.max(...nearBounce) < 0.008 || Math.max(...diff(nearBounce, movedBounce).map(Math.abs)) < 0.005)
        throw new Error('Moving real point light did not change isolated GI bounce: ' + JSON.stringify(results));
      if (Math.max(...bothBounce) < 0.008 || Math.max(...diff(bothBounce, bothMovedBounce).map(Math.abs)) < 0.005 ||
          !near(nearBounce, bothBounce, 0.008) || !near(movedBounce, bothMovedBounce, 0.008))
        throw new Error('SH changed or suppressed the isolated light-dependent GI bounce: ' + JSON.stringify(results));
      // Scene-owned point light is used by default in both direct and GI paths.
      await wait(() => owned.setDiffuseEnvironmentSH(null), 'environment off');
      const state=owned.getProgrammaticSceneState();if(!state||state.lights.length!==1)throw new Error('Programmatic light missing');
      owned.render(frame);await wait(()=>owned.device.queue.onSubmittedWorkDone(),'scene-light direct fence');
      const sceneDirect=Array.from((await wait(capture,'scene-light direct')).slice(0,3),linear);
      await wait(()=>owned.renderWithPatchGi(frame),'scene-light GI');
      await wait(()=>owned.device.queue.onSubmittedWorkDone(),'scene-light GI fence');
      const sceneGi=Array.from((await wait(capture,'scene-light GI')).slice(0,3),linear);
      if(!near(sceneDirect,nearDirect,.015)||!near(sceneGi,nearGi,.015))
        throw new Error('Scene light differs from equivalent explicit point light');
      await wait(()=>owned.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,lights:[{lightIndex:state.lights[0]!.lightIndex,intensity:0}]}),'light intensity off');
      if(owned.patchGiStatus.state!=='ready')throw new Error('Light-only update invalidated GI: '+JSON.stringify(owned.patchGiStatus));
      owned.render(frame);await wait(()=>owned.device.queue.onSubmittedWorkDone(),'updated direct fence');
      const updatedDirect=Array.from((await wait(capture,'updated direct')).slice(0,3),linear);
      await wait(()=>owned.renderWithPatchGi(frame),'updated GI');
      await wait(()=>owned.device.queue.onSubmittedWorkDone(),'updated GI fence');
      const updatedGi=Array.from((await wait(capture,'updated GI')).slice(0,3),linear);
      if(!near(updatedDirect,offDirect,.015)||!near(updatedGi,offGi,.015))throw new Error('Light-only update failed');
      const node=state.nodes[0]!,matrix=new Float32Array(node.localMatrix);matrix[12]+=.25;
      await wait(()=>owned.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:node.nodeIndex,localMatrix:matrix}]}),'geometry update');
      if(owned.patchGiStatus.state!=='ready')throw new Error('Geometry update made GI unavailable');
      await wait(()=>owned.renderWithPatchGi(frame),'GI after geometry update');
      await wait(()=>owned.device.queue.onSubmittedWorkDone(),'GI after geometry update fence');
      await wait(()=>owned.setProgrammaticScene(programmaticGiSample()),'recommit');
      if(owned.patchGiStatus.state!=='ready'||owned.patchGiStatus.patchCount!==4)throw new Error('Recommit did not restore GI');

      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'Public programmatic patch GI and diffuse SH isolated on one synthetic scene.\\n' +
        JSON.stringify({ results, patchGi: owned.patchGiStatus,
          capture: 'center pixel from browser PNG after queue completion, sRGB converted to linear' }, null, 2);
    } catch (error) {
      status = 'fail'; message = String(error instanceof Error ? error.stack ?? error.message : error) +
        (errors.length ? '\nGPU diagnostics: ' + errors.join(' | ') : '');
    } finally {
      if (renderer) retirements.push(() => renderer!.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => renderer?.device.destroy());
      let timedOut = false;
      try { await wait(() => cleanup, 'cleanup', 5000); }
      catch (error) { cleanupPending = true; timedOut = /timed out/.test(String(error)); status = 'fail'; message += '\nCleanup pending or failed: ' + String(error); }
      const publish = () => { output.dataset.state = status; output.textContent = status.toUpperCase() + ': ' + message; };
      publish(); button.disabled = cleanupPending;
      if (timedOut) void cleanup.then(() => {
        message += '\nLate cleanup completed; device released.'; publish(); button.disabled = false;
      }, error => { message += '\nLate cleanup failed: ' + String(error); publish(); });
    }
  })();
});
