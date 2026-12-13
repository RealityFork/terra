import type { TerraStaticGlbRendererFrameDiagnostics } from './static-glb-renderer.ts';

export interface TerraStaticCpuTimingOptions {
  /** Sample every Nth covered frame attempt. Defaults to 30. */
  readonly sampleEvery?: number;
}

export type TerraStaticCpuFramePhase = 'prepare' | 'deform' | 'lodSelection' | 'shadowFit' | 'shadow' | 'color' | 'postprocess' | 'submit';

export interface TerraStaticCpuFrameTimingSample {
  readonly frameId: number;
  readonly mode: TerraStaticGlbRendererFrameDiagnostics['mode'];
  readonly unit: 'milliseconds';
  /** Sum of the synchronous spans included in this sample. */
  readonly duration: number;
  readonly phases: Readonly<Partial<Record<TerraStaticCpuFramePhase, number>>>;
}

export type TerraStaticRendererSetupPhase =
  | 'base-pipelines' | 'direct-light-pipelines' | 'hdr-tonemap' | 'blend-pipelines'
  | 'directional-shadow-pipelines' | 'mixed-shadow-pipelines' | 'lod-scene';

export interface TerraStaticRendererSetupTimingSample {
  /** Wall time. Includes promise waits during resource setup. */
  readonly elapsedMilliseconds: number;
  readonly attempts: number;
  readonly outcome: 'fulfilled' | 'rejected';
}

export interface TerraStaticCpuTimingStatus {
  readonly state: 'disabled' | 'ready';
  /** Measured CPU spans for the currently reported frame, if sampled. */
  readonly sample: TerraStaticCpuFrameTimingSample | null;
  readonly setup: Readonly<Partial<Record<TerraStaticRendererSetupPhase, TerraStaticRendererSetupTimingSample>>>;
}

export interface StaticRendererCpuFrameTiming {
  start(phase: TerraStaticCpuFramePhase): void;
  stop(): void;
  publish(frame: Pick<TerraStaticGlbRendererFrameDiagnostics, 'frameId' | 'mode'>): void;
}

export const disabledStaticRendererCpuTiming: TerraStaticCpuTimingStatus = Object.freeze({
  state: 'disabled', sample: null, setup: Object.freeze({}),
});

export function createStaticRendererCpuProfiler(
  { sampleEvery = 30 }: TerraStaticCpuTimingOptions, now: () => number = () => performance.now(),
) {
  let attempts = 0;
  let sample: TerraStaticCpuFrameTimingSample | null = null;
  let setup: TerraStaticCpuTimingStatus['setup'] = Object.freeze({});

  return {
    status(frameId: number | undefined): TerraStaticCpuTimingStatus {
      return Object.freeze({ state: 'ready', sample: sample?.frameId === frameId ? sample : null, setup });
    },

    beginFrame(): StaticRendererCpuFrameTiming | undefined {
      attempts = (attempts + 1) % sampleEvery;
      if (attempts !== 0) return undefined;
      const phases: Partial<Record<TerraStaticCpuFramePhase, number>> = {};
      let current: TerraStaticCpuFramePhase | undefined;
      let start = 0;
      let duration = 0;

      function close(end: number): void {
        if (!current) return;
        const elapsed = Math.max(0, end - start);
        phases[current] = (phases[current] ?? 0) + elapsed;
        duration += elapsed;
        current = undefined;
      }

      return {
        start(phase) {
          const time = now();
          close(time);
          current = phase;
          start = time;
        },
        stop() {
          if (current) close(now());
        },
        publish({ frameId, mode }) {
          if (current) close(now());
          sample = Object.freeze({
            frameId, mode, unit: 'milliseconds', duration, phases: Object.freeze(phases),
          });
        },
      };
    },

    async measureSetup<T>(phase: TerraStaticRendererSetupPhase, run: () => Promise<T>): Promise<T> {
      const start = now();
      let outcome: TerraStaticRendererSetupTimingSample['outcome'] = 'rejected';
      try {
        const value = await run();
        outcome = 'fulfilled';
        return value;
      } finally {
        const result = Object.freeze({
          elapsedMilliseconds: Math.max(0, now() - start),
          attempts: (setup[phase]?.attempts ?? 0) + 1,
          outcome,
        });
        setup = Object.freeze({ ...setup, [phase]: result });
      }
    },
  };
}

export type StaticRendererCpuProfiler = ReturnType<typeof createStaticRendererCpuProfiler>;

export function measureStaticRendererSetup<T>(
  profiler: StaticRendererCpuProfiler | undefined, phase: TerraStaticRendererSetupPhase, run: () => Promise<T>,
): Promise<T> {
  return profiler ? profiler.measureSetup(phase, run) : run();
}
