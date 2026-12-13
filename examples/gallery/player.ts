import type { TerraStaticGlbRenderer } from '@realityfork/terra/render';
import type { FrameCaptureReport } from '@realityfork/terra/performance';
import { monitorFrames } from '../../docs/agent/code/frame-monitor';
import { openLocalAudio } from '../../docs/agent/code/local-audio';
import { bindOrbit } from './orbit';
import { mount, type Scene, type SceneAction } from './stage';

interface Options {
  paused: boolean;
  model?: ArrayBuffer;
  onError(error: unknown): void;
  onAction(action: SceneAction): void;
  onAim(value: number): void;
  onAudioError(message: string): void;
  onStats(report: FrameCaptureReport, diagnostics: TerraStaticGlbRenderer['lastFrameDiagnostics']): void;
}

export async function play(canvas: HTMLCanvasElement, scene: Scene, options: Options) {
  const view = await mount(canvas, scene, options.model).catch(error => {
    scene.dispose?.();
    throw error;
  });
  let resizing: Promise<void> | undefined;
  let yaw = scene.yaw, pitch = scene.pitch, zoom = 1, seconds = 0;
  let previous = 0, frame = 0, stopped = false, paused = options.paused;
  let audio: ReturnType<typeof openLocalAudio> | undefined;
  let measuring = false;
  const controller = new AbortController();
  // Fetch the immutable diagnostics snapshot once per report, outside the measured draw.
  const monitor = monitorFrames(render, report => options.onStats(report, view.diagnostics), 30);
  const clamp = (x: number, min: number, max: number) => Math.min(max, Math.max(min, x));

  function schedule() {
    if (frame || stopped || resizing || document.hidden) return;
    frame = requestAnimationFrame(measuring && !paused ? monitor.render : render);
  }
  function fail(error: unknown) {
    if (stopped) return;
    stopped = true;
    audio?.pause();
    options.onError(error);
  }
  function render(now: number) {
    frame = 0;
    if (stopped) return;
    if (!paused && previous) seconds += Math.min(0.1, (now - previous) / 1000);
    previous = now;
    try {
      const pending = view.resize();
      if (pending) {
        resizing = pending.then(() => {
          resizing = undefined;
          previous = 0;
          monitor.reset();
          schedule();
        }, fail);
        return;
      }
      const sample = audio?.sample();
      view.draw(sample?.seconds ?? seconds, yaw, pitch, zoom, sample);
      if (scene.action) options.onAction(scene.action);
      if (!paused) schedule();
    } catch (error) {
      fail(error);
    }
  }
  function orbit(dx: number, dy: number, scale = 1) {
    yaw -= dx;
    pitch = clamp(pitch + dy, scene.orbit?.minPitch ?? -1.54, 1.54);
    zoom = clamp(zoom * scale, scene.orbit?.minZoom ?? 0.35, scene.orbit?.maxZoom ?? 3.5);
    schedule();
  }
  function sync() {
    previous = 0;
    monitor.reset();
    if (paused || stopped || document.hidden) audio?.pause();
    else void audio?.play();
    schedule();
  }
  function removeTrack() {
    const old = audio;
    audio = undefined;
    return old?.dispose();
  }

  try {
    view.draw(0, yaw, pitch, zoom);
  } catch (error) {
    scene.dispose?.();
    await view.dispose();
    throw error;
  }
  bindOrbit(canvas, controller.signal, orbit, scene.action?.aim ? (x, y) => {
    const value = view.aim(x, y);
    if (value !== undefined) options.onAim(value);
  } : undefined);
  document.addEventListener('visibilitychange', sync, { signal: controller.signal });
  const resize = new ResizeObserver(() => { monitor.reset(); schedule(); });
  resize.observe(canvas);
  schedule();
  return {
    action: scene.action,
    control: scene.control,
    adjust(value: number) {
      scene.control?.set(value);
      schedule();
    },
    setTrack(file?: File) {
      void removeTrack();
      if (file) {
        try {
          audio = openLocalAudio(file, message => {
            void removeTrack();
            options.onAudioError(message);
          });
        } catch {
          options.onAudioError('This browser could not open the audio device.');
        }
      }
      sync();
    },
    measure(enabled: boolean) {
      measuring = enabled;
      monitor.reset();
    },
    pause(value: boolean) {
      if (paused === value) return;
      paused = value;
      sync();
    },
    reset() {
      yaw = scene.yaw;
      pitch = scene.pitch;
      zoom = 1;
      seconds = previous = 0;
      scene.reset?.();
      audio?.rewind();
      monitor.reset();
      schedule();
    },
    async dispose() {
      stopped = true;
      cancelAnimationFrame(frame);
      controller.abort();
      resize.disconnect();
      scene.dispose?.();
      await resizing;
      await Promise.all([removeTrack(), view.dispose()]);
    },
  };
}
