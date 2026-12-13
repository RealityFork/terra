import type { FrameDriver } from './runtime/types.ts';

export interface FrameCaptureOptions {
  /** Number of complete frame intervals in a capture. Defaults to 300. */
  frames?: number;
  /** Monotonic clock in milliseconds, for synchronous callback work. */
  now?: () => number;
}

export interface FrameMetric {
  mean: number;
  p50: number;
  p95: number;
  max: number;
}

export interface FrameCaptureReport {
  version: 1;
  frames: number;
  targetFrames: number;
  fps: number | null;
  frameIntervalMs: FrameMetric | null;
  cpuWorkMs: FrameMetric | null;
}

function summarize(buffer: Float64Array, count: number): FrameMetric | null {
  if (count === 0) return null;
  const sorted = buffer.slice(0, count).sort();
  return {
    mean: sorted.reduce((sum, value) => sum + value, 0) / count,
    p50: sorted[Math.ceil(count * 0.50) - 1],
    p95: sorted[Math.ceil(count * 0.95) - 1],
    max: sorted[count - 1],
  };
}

/** Wrap one synchronous animation loop. Create a fresh capture for each run. */
export function createFrameCapture({ frames = 300, now = () => performance.now() }: FrameCaptureOptions = {}) {
  if (!Number.isSafeInteger(frames) || frames < 1) throw new RangeError('frames must be a positive safe integer');
  const intervals = new Float64Array(frames);
  const work = new Float64Array(frames);
  let count = 0;
  let previousStart: number | undefined;
  let previousWork = 0;
  let interruption = 0;

  function wrap(callback: (timestampMs: number) => void) {
    return (timestampMs: number): void => {
      if (count < frames && previousStart !== undefined && timestampMs > previousStart) {
        intervals[count] = timestampMs - previousStart;
        work[count++] = previousWork;
      }
      previousStart = undefined;
      if (count === frames) return callback(timestampMs);
      const generation = interruption;
      const start = now();
      callback(timestampMs);
      // The callback may have paused or replaced the scene during this draw.
      if (generation !== interruption) return;
      previousWork = now() - start;
      previousStart = timestampMs;
    };
  }

  return {
    wrap,
    /** Pass to createApp({ driver }). Cancellation is forwarded to the same scheduler. */
    driver(base: FrameDriver = {
      request: callback => requestAnimationFrame(callback),
      cancel: id => cancelAnimationFrame(id),
    }): FrameDriver {
      return {
        request: callback => base.request(count === frames ? callback : wrap(callback)),
        cancel: id => base.cancel(id),
      };
    },
    get complete() { return count === frames; },
    /** Break the interval across a pause, tab switch or scene change. Retains completed samples. */
    interrupt() {
      interruption++;
      previousStart = undefined;
    },
    /** Compute percentiles on demand, outside the measured frame. */
    report(): FrameCaptureReport {
      const frameIntervalMs = summarize(intervals, count);
      return {
        version: 1, frames: count, targetFrames: frames,
        fps: frameIntervalMs ? 1000 / frameIntervalMs.mean : null,
        frameIntervalMs, cpuWorkMs: summarize(work, count),
      };
    },
  };
}
