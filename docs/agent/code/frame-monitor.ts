import { createFrameCapture, type FrameCaptureReport } from '@realityfork/terra/performance';

/**
 * Wrap the existing synchronous requestAnimationFrame callback. Each report covers
 * one complete window. The caller owns scheduling and calls reset on a time gap.
 */
export function monitorFrames(
  draw: (now: number) => void, publish: (result: FrameCaptureReport) => void, frames = 60,
) {
  let capture = createFrameCapture({ frames });
  let wrapped = capture.wrap(draw);

  function reset() {
    capture = createFrameCapture({ frames });
    wrapped = capture.wrap(draw);
  }

  return {
    render(now: number) {
      wrapped(now);
      if (capture.complete) {
        const report = capture.report();
        reset();
        publish(report);
      }
    },
    reset,
  };
}
