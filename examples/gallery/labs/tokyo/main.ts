import {
  createTerraStaticGlbRenderer, terraFitCameraBounds, terraOrbitPerspectiveFrame,
  type TerraStaticGlbRendererDirectLight,
} from '@realityfork/terra/render';
import { mat4 } from '../engine-lab.ts';
import modelUrl from '../../assets/tokyo/littlest-tokyo.glb?url&no-inline';

const canvas = document.querySelector<HTMLCanvasElement>('canvas')!;
const status = document.querySelector<HTMLOutputElement>('#status')!;
const controls = document.querySelector<HTMLElement>('#controls')!;
const togglePlay = document.querySelector<HTMLButtonElement>('#play')!;
const timeline = document.querySelector<HTMLInputElement>('#time')!;
const timestamp = document.querySelector<HTMLOutputElement>('#timestamp')!;
const duration = document.querySelector<HTMLSpanElement>('#duration')!;
const nativeSampling = import.meta.env.DEV && new URLSearchParams(location.search).get('aa') === 'native';

// Keep room for HDR targets from the previous size while the GPU finishes them.
const maxRenderPixels = 4_194_304;
const maxRenderDimension = 8192;

const directLights: readonly TerraStaticGlbRendererDirectLight[] = [
  { kind: 'directional', light: { directionToLight: [0.4, 0.8, 0.45], irradiance: [3.1, 2.5, 1.85] } },
  { kind: 'directional', light: { directionToLight: [-0.7, 0.27, 0.52], irradiance: [0.67, 1.02, 1.23] } },
  { kind: 'directional', light: { directionToLight: [-0.18, 0.57, -0.81], irradiance: [1.05, 0.84, 0.60] } },
];

function reportError(error: unknown) {
  status.hidden = false;
  status.dataset.state = 'error';
  status.textContent = error instanceof Error ? error.message : String(error);
  console.error(error);
}

async function start() {
  const response = await fetch(modelUrl);
  if (!response.ok) throw new Error(`Could not load the model (HTTP ${response.status}).`);
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    animation: 'trs', canvasSizing: 'backing-store', directLighting: 'bounded',
    outputColor: 'hdr-reinhard', hdrEdgeAa: true,
  });
  let frameRequest = 0;
  try {
    await renderer.setScene(await response.arrayBuffer());
    const clip = renderer.animations[0];
    if (!clip || clip.duration <= 0) throw new Error('The model has no playable animation.');
    const diffuse = new Float32Array(27);
    diffuse.set([1.42, 1.56, 1.64]);
    await renderer.setDiffuseEnvironmentSH(diffuse);
    await renderer.setHdrExposure(1.18);
    await renderer.selectAnimation(clip.index, { loop: true });
    const fit = terraFitCameraBounds(renderer.getSceneWorldBounds());
    if (!fit) throw new Error('Could not determine the scene bounds.');
    const { radius, center } = fit;
    center[1] -= radius * 0.20;

    let yaw = 0.63;
    let pitch = 0.32;
    let zoom = 1;
    let dragging = false;
    let playing = true;
    let time = 0;
    let renderedTime = -1;
    let previous = 0;
    let stopped = false;
    const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
    const viewProjection = mat4.create();
    timeline.max = String(clip.duration);
    duration.textContent = clip.duration.toFixed(1).padStart(4, '0');

    function setPlaying(enabled: boolean) {
      playing = enabled;
      togglePlay.textContent = playing ? 'Pause' : 'Play';
    }
    setPlaying(!reducedMotion.matches);
    togglePlay.addEventListener('click', () => setPlaying(!playing));
    timeline.addEventListener('input', () => {
      setPlaying(false);
      time = timeline.valueAsNumber;
    });

    function orbit(dx: number, dy: number) {
      yaw += dx;
      pitch = Math.max(-0.38, Math.min(1.32, pitch + dy));
    }
    canvas.addEventListener('pointerdown', event => {
      if (!event.isPrimary || event.button !== 0) return;
      dragging = true;
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener('lostpointercapture', () => { dragging = false; });
    canvas.addEventListener('pointermove', event => {
      if (dragging && canvas.hasPointerCapture(event.pointerId)) orbit(-event.movementX * 0.006, event.movementY * 0.006);
    });
    canvas.addEventListener('wheel', event => {
      event.preventDefault();
      zoom = Math.max(0.67, Math.min(2.3, zoom * Math.exp(Math.sign(event.deltaY) * 0.105)));
    }, { passive: false });
    canvas.addEventListener('keydown', event => {
      switch (event.key) {
        case 'ArrowLeft': orbit(-0.12, 0); break;
        case 'ArrowRight': orbit(0.12, 0); break;
        case 'ArrowUp': orbit(0, 0.12); break;
        case 'ArrowDown': orbit(0, -0.12); break;
        default: return;
      }
      event.preventDefault();
    });

    function stop() {
      if (stopped) return;
      stopped = true;
      cancelAnimationFrame(frameRequest);
      renderer.dispose();
    }
    window.addEventListener('pagehide', event => { if (!event.persisted) stop(); });

    async function draw(now: number) {
      if (stopped) return;
      try {
        const seconds = previous ? Math.min(0.08, (now - previous) / 1000) : 0;
        previous = now;
        if (playing) time = (time + seconds) % clip.duration;
        if (!reducedMotion.matches && !dragging && playing) orbit(seconds * 0.065, 0);
        if (time !== renderedTime) {
          await renderer.sampleAnimation(time);
          timeline.value = String(time);
          timestamp.value = time.toFixed(1).padStart(4, '0') + ' s';
          renderedTime = time;
        }

        const cssWidth = Math.max(1, canvas.clientWidth);
        const cssHeight = Math.max(1, canvas.clientHeight);
        const sampling = nativeSampling ? 1 : 2;
        const pixelRatio = Math.min(
          devicePixelRatio * sampling,
          Math.sqrt(maxRenderPixels / (cssWidth * cssHeight)),
          maxRenderDimension / Math.max(cssWidth, cssHeight),
        );
        const width = Math.max(1, Math.floor(cssWidth * pixelRatio));
        const height = Math.max(1, Math.floor(cssHeight * pixelRatio));
        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width;
          canvas.height = height;
          await renderer.prepareHdrTarget();
        }
        if (stopped) return;
        const aspect = cssWidth / cssHeight;
        const distance = radius * 2.12 * Math.max(1, 0.90 / aspect) * zoom;
        const pose = terraOrbitPerspectiveFrame(center, radius, yaw, pitch, distance, aspect, 0.88);
        // Tighten the depth range around the diorama so close layers retain precision.
        const near = Math.max(radius * 0.02, distance - radius * 1.45);
        const far = distance + radius * 1.65;
        pose.projection[10] = far / (near - far);
        pose.projection[14] = near * far / (near - far);
        mat4.multiply(viewProjection, pose.projection, pose.view);
        renderer.render({
          viewProjectionMatrix: viewProjection,
          cameraPosition: pose.eye,
          backgroundColorLinear: [0.032, 0.067, 0.069],
        }, { directLights });
        if (status.dataset.state !== 'ready') {
          status.dataset.state = 'ready';
          status.hidden = true;
          controls.hidden = false;
        }
        frameRequest = requestAnimationFrame(draw);
      } catch (error) {
        if (!stopped) {
          stop();
          reportError(error);
        }
      }
    }
    await renderer.prepareHdrTarget();
    frameRequest = requestAnimationFrame(draw);
  } catch (error) {
    renderer.dispose();
    throw error;
  }
}
void start().catch(reportError);
