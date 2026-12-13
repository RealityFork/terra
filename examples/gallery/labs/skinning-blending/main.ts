import {
  createTerraStaticGlbRenderer, terraOrbitPerspectiveFrame,
  type AnimationMixerLayer, type TerraStaticGlbRendererDirectLight,
} from '@realityfork/terra/render';
import { mat4 } from '../engine-lab.ts';
import { createRunner } from './runner.ts';

const canvas = document.querySelector<HTMLCanvasElement>('canvas')!;
const status = document.querySelector<HTMLOutputElement>('#status')!;
const controls = document.querySelector<HTMLFieldSetElement>('#controls')!;
const play = document.querySelector<HTMLButtonElement>('#play')!;
const gait = document.querySelector<HTMLInputElement>('#gait')!;
const presets = [...document.querySelectorAll<HTMLButtonElement>('[data-gait]')];
const weights = [...document.querySelectorAll<HTMLProgressElement>('.level progress')];
const readouts = [...document.querySelectorAll<HTMLOutputElement>('.level output')];

const lights: readonly TerraStaticGlbRendererDirectLight[] = [
  { kind: 'directional', light: { directionToLight: [-0.45, 0.72, 0.66], irradiance: [3.3, 2.85, 2.34] } },
  { kind: 'directional', light: { directionToLight: [0.69, 0.25, 0.38], irradiance: [0.84, 1.35, 1.56] } },
  { kind: 'directional', light: { directionToLight: [0.35, 0.72, -0.62], irradiance: [2.38, 2.16, 1.73] } },
  { kind: 'directional', light: { directionToLight: [-0.62, -0.42, -0.37], irradiance: [0.33, 0.42, 0.47] } },
];
const center = [0, 1.02, 0] as const;
const maxRenderPixels = 4_194_304;

function reportError(error: unknown) {
  console.error(error);
  status.hidden = false;
  status.dataset.state = 'error';
  status.textContent = error instanceof Error ? error.message : String(error);
}

async function makeDeckImage(): Promise<Uint8Array> {
  const size = 192;
  const image = new OffscreenCanvas(size, size);
  const context = image.getContext('2d');
  if (!context) throw new Error('Could not prepare the platform material.');
  const pixels = context.createImageData(size, size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = (x + 0.5) / size * 2 - 1;
      const v = (y + 0.5) / size * 2 - 1;
      // Static staining under the test lane gives the model a visible ground reference.
      const falloff = Math.exp(-3 * (u * u / 0.105 + v * v / 0.38));
      const grain = 1 - 0.024 * (Math.sin(x * 57.37 + y * 9.17) * 0.5 + 0.5);
      const tone = Math.round(255 * (1 - 0.40 * falloff) * grain);
      pixels.data.set([tone, tone, tone, 255], (y * size + x) * 4);
    }
  }
  context.putImageData(pixels, 0, 0);
  const png = await image.convertToBlob({ type: 'image/png' });
  return new Uint8Array(await png.arrayBuffer());
}

async function start() {
  const model = createRunner(await makeDeckImage());
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    morphSkinPnt: 'bounded-draws',
    canvasSizing: 'backing-store',
    directLighting: 'bounded',
    outputColor: 'hdr-reinhard',
    hdrEdgeAa: true,
  });

  let frameId = 0;
  let stopped = false;
  function stop() {
    if (stopped) return;
    stopped = true;
    cancelAnimationFrame(frameId);
    renderer.dispose();
  }

  try {
    await renderer.setScene(model.bytes);
    const [idle, walk, run] = renderer.morphSkinClips;
    if (!idle || !walk || !run || Math.min(idle.duration, walk.duration, run.duration) <= 0) {
      throw new Error('Idle, walk, and run clips are required.');
    }
    document.querySelector('#joint-count')!.textContent = String(model.jointCount);
    document.querySelector('#triangle-count')!.textContent = model.triangleCount.toLocaleString('en');
    const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
    let playing = !reducedMotion.matches;
    let desiredGait = 0;
    let blend = 0;
    let idleTime = 0;
    let stridePhase = 0;
    let previous = 0;
    let yaw = 0.53;
    let pitch = 0.14;
    let zoom = 1;
    let pointer: { id: number; x: number; y: number } | undefined;
    let lastShown = '';
    const viewProjection = mat4.create();
    play.textContent = playing ? 'Pause' : 'Play';

    function setGait(value: number) {
      desiredGait = value;
      for (const preset of presets) preset.setAttribute('aria-pressed', String(Number(preset.dataset.gait) === value));
    }

    gait.addEventListener('input', () => setGait(gait.valueAsNumber));
    for (const preset of presets) preset.addEventListener('click', () => {
      gait.value = preset.dataset.gait!;
      setGait(gait.valueAsNumber);
    });
    play.addEventListener('click', () => {
      playing = !playing;
      play.textContent = playing ? 'Pause' : 'Play';
    });

    function orbit(dx: number, dy: number) {
      yaw += dx;
      pitch = Math.max(-0.22, Math.min(1.10, pitch + dy));
    }

    canvas.addEventListener('pointerdown', event => {
      if (!event.isPrimary || event.button !== 0) return;
      canvas.setPointerCapture(event.pointerId);
      pointer = { id: event.pointerId, x: event.clientX, y: event.clientY };
    });
    canvas.addEventListener('lostpointercapture', () => { pointer = undefined; });
    canvas.addEventListener('pointermove', event => {
      if (pointer?.id !== event.pointerId) return;
      orbit((pointer.x - event.clientX) * 0.006, (event.clientY - pointer.y) * 0.006);
      pointer.x = event.clientX;
      pointer.y = event.clientY;
    });
    canvas.addEventListener('wheel', event => {
      event.preventDefault();
      zoom = Math.max(0.78, Math.min(2.1, zoom * Math.exp(Math.sign(event.deltaY) * 0.10)));
    }, { passive: false });
    canvas.addEventListener('keydown', event => {
      switch (event.key) {
        case 'ArrowLeft': orbit(-0.13, 0); break;
        case 'ArrowRight': orbit(0.13, 0); break;
        case 'ArrowUp': orbit(0, 0.13); break;
        case 'ArrowDown': orbit(0, -0.13); break;
        default: return;
      }
      event.preventDefault();
    });

    window.addEventListener('pagehide', event => { if (!event.persisted) stop(); });

    async function draw(now: number) {
      if (stopped) return;
      try {
        const dt = previous ? Math.min(0.08, (now - previous) / 1000) : 0;
        previous = now;
        // A shared stride phase keeps the foot contacts aligned when blending walk and run.
        blend += (desiredGait - blend) * (1 - Math.exp(-dt * 10));
        if (Math.abs(blend - desiredGait) < 0.001) blend = desiredGait;
        const idleWeight = Math.max(0, 1 - blend);
        const runWeight = Math.max(0, blend - 1);
        const walkWeight = 1 - idleWeight - runWeight;
        if (playing) {
          idleTime = (idleTime + dt) % idle.duration;
          stridePhase = (stridePhase + dt * ((1 - runWeight) / walk.duration + runWeight / run.duration)) % 1;
        }
        const layers: readonly AnimationMixerLayer[] = [
          { clipIndex: idle.index, elapsedSeconds: idleTime, weight: idleWeight, loop: true },
          { clipIndex: walk.index, elapsedSeconds: stridePhase * walk.duration, weight: walkWeight, loop: true },
          { clipIndex: run.index, elapsedSeconds: stridePhase * run.duration, weight: runWeight, loop: true },
        ];

        const cssWidth = Math.max(1, canvas.clientWidth);
        const cssHeight = Math.max(1, canvas.clientHeight);
        const ratio = Math.min(devicePixelRatio * 1.65, Math.sqrt(maxRenderPixels / (cssWidth * cssHeight)),
          8192 / Math.max(cssWidth, cssHeight));
        const width = Math.max(1, Math.floor(cssWidth * ratio));
        const height = Math.max(1, Math.floor(cssHeight * ratio));
        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width;
          canvas.height = height;
          await renderer.prepareHdrTarget();
        }
        if (stopped) return;

        const aspect = cssWidth / cssHeight;
        const distance = 4.53 * Math.max(1, 0.98 / aspect) * zoom;
        const view = terraOrbitPerspectiveFrame(center, 1.7, yaw, pitch, distance, aspect, 0.84);
        const near = Math.max(0.1, distance - 2.3), far = distance + 2.3;
        view.projection[10] = far / (near - far);
        view.projection[14] = near * far / (near - far);
        mat4.multiply(viewProjection, view.projection, view.view);
        renderer.render({
          viewProjectionMatrix: viewProjection, cameraPosition: view.eye, backgroundColorLinear: [0.37, 0.49, 0.44],
        }, { directLights: lights, morphSkinLayers: layers });

        const idlePercent = Math.round(idleWeight * 100), runPercent = Math.round(runWeight * 100);
        const percentages = [idlePercent, 100 - idlePercent - runPercent, runPercent];
        const shown = percentages.join('/');
        if (shown !== lastShown) {
          lastShown = shown;
          for (const [i, value] of percentages.entries()) {
            weights[i]!.value = value / 100;
            readouts[i]!.value = value + '%';
          }
        }
        if (status.dataset.state !== 'ready') {
          status.dataset.state = 'ready';
          status.hidden = true;
          controls.disabled = false;
          play.disabled = false;
        }
        frameId = requestAnimationFrame(draw);
      } catch (error) {
        if (!stopped) {
          stop();
          reportError(error);
        }
      }
    }

    frameId = requestAnimationFrame(draw);
  } catch (error) {
    stop();
    throw error;
  }
}

void start().catch(reportError);
