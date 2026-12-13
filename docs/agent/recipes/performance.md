# Find the rendering limit and select an optimization

For streaming, terrain caching or frame-time diagnosis, go directly to the [worked recipes](world-and-frame-time.md).

## Diagnose stutter

Reproduce the hitch on one route and [capture intervals](#capture-fps-and-cpu-work). Check `max` along with p95. A single stall in 300 frames can disappear from p95.

| Observation | Next check |
| --- | --- |
| Long intervals coincide with long synchronous work | Time simulation, loading and renderer submission separately. For spikes during travel, [separate arrival and first draw](world-and-frame-time.md#measure-loading-and-steady-frames-separately). |
| Intervals jump while callback work stays short | Compare available GPU spans by frame ID. Reduce backing resolution alone, then restore it. Check async waits and competing main-thread tasks before attributing the gap to GPU work. |
| Intervals are smooth but motion steps or drifts | Count fixed ticks per displayed frame. Interpolate previous and current poses with `alpha` in extract. Use the same display pose for the follow camera. Reset both poses on teleport. |
| Movement loses time after a pause or spike | Compare raw elapsed seconds with `frameDt` and the change in `app.discardedSimulationTime`. The latter counts whole fixed steps discarded after `maxSubSteps`. It excludes time already clipped by `maxFrameDt`. |

For example, with `fixedStep: 0.02`, `maxFrameDt: 0.1` and `maxSubSteps: 3`, a fresh stopped App stepped by 0.2 s runs three ticks. It clips 0.1 s before simulation and adds 0.04 s to the discarded counter.

## Capture FPS and CPU work

Use [frame-monitor.ts](../code/frame-monitor.ts) for a live overlay with a synchronous animation loop. Construct one monitor, request `monitor.render` in place of the ordinary callback and leave scheduling inside the application. Call `monitor.reset()` when pausing, switching scenes, hiding the page or changing what is measured. Each report includes FPS, the mean and p95 of the full frame interval, and CPU work inside the wrapped callback. The first call of each window starts an interval. Keep the display silent until it receives a complete report. CPU work excludes asynchronous GPU execution.

Use the public `@realityfork/terra/performance` entry in the diagnostic launch path. The normal launch uses its existing driver. For a runtime app, select the driver once during setup:

```ts
import { createApp } from '@realityfork/terra/runtime';

const profiling = new URLSearchParams(location.search).has('profile');
const capture = profiling
  ? (await import('@realityfork/terra/performance')).createFrameCapture({ frames: 300 })
  : undefined;
const app = createApp({ driver: capture?.driver() });
// Install the same modules and assets in both modes, then start the app.
app.start();
```

For a renderer-only application, wrap the existing outermost synchronous update-and-render callback once with `capture.wrap(frame)`. Schedule that same wrapped callback on **every** animation request, including recursive requests. Use the original callback in normal runs. Both integrations use the same report. A capture covers one loop.

1. For steady state, start the measured route after assets and pipelines are warm. When using the runtime driver, warm the scene in a separate run or via manual steps before starting the automatic loop. Record cold launch separately. Keep the tab visible. Call `capture.interrupt()` across stops or visibility changes to discard the open interval.
2. From an external harness or diagnostics command, read `capture.complete`, then save `capture.report()` as JSON with the build, browser, adapter, backing resolution, route, active population and feature settings. The default window is 300 complete frame intervals. An early report includes its actual sample count. No display or logging is installed.
3. Compare `frameIntervalMs.p95` and `cpuWorkMs.p95` at identical settings. FPS is 1000 divided by the mean callback-start interval. CPU work measures elapsed synchronous time inside the whole callback, including simulation and render submission. Presentation timing, async work, worker time and GPU completion are outside that measurement.
4. To investigate a slow run, enable renderer `cpuTiming: { sampleEvery: 30 }` and `gpuTiming: { sampleEvery: 30 }` at renderer creation. Inspect `cpuTimingStatus`, `gpuTimingStatus` and `lastFrameDiagnostics` separately. Match asynchronous GPU samples to CPU samples by `frameId`. CPU `duration` uses milliseconds. GPU `duration` covers the color pass in nanoseconds, so divide by 1,000,000 to compare units. Keep `coverage` and any other pass spans separately. Record missing GPU samples as unavailable. Avoid waiting for GPU results inside the frame.

## Measure a repeatable frame

Use the same scene, camera path, backing dimensions, active object count and features for both runs. Record startup-to-first-visible-frame separately from steady state. Compare frame interval p50 and p95 under the same presentation policy. Label GPU completion separately if measured. Use `cpuTimingStatus` and `gpuTimingStatus` when available, with the measured pass coverage. A CPU duration around submission does not measure completed GPU work. For custom passes use `createGpuTimingProfiler` and request timestamp support when available. Keep asynchronous samples out of the critical path. Host-owned render passes can be labeled and timed. The public GPU crowd helper owns its internal animation compute passes and does not expose individual timestamp hooks. Report those costs as part of the grouped GPU interval if you measure them together.

| Measured problem | First change to test |
| --- | --- |
| CPU spends time building draw data for repeated objects | Share resident assets, use instancing or a mixed scene, and upload changed transforms together. Check `lastFrameDiagnostics` for confirmed draw behavior. |
| More animated actors multiply skinning work | Try shared phases and GPU skinning with [crowd draw](animation.md). Check CPU simulation separately. |
| GPU cost tracks drawn triangles | Try compatible GPU LOD and compaction. Capture selected levels and mode with a near/far route. |
| GPU cost tracks pixels or overdraw | Isolate the pass using a resolution sweep. Reduce overlapping transparent layers. Move stable procedural evaluation out of the pixel loop when a cached grid or mesh provides enough accuracy. |
| Spikes follow travel or asset arrival | Separate load, decode, upload and first draw. Budget new integrations and keep a ready coarse representation during upgrades. |

### Local mesh LOD

Set `gpuLod: true` on an eligible static renderer. Call `renderWithGpuLod` with the actual view, projection, near plane, vertical FOV and pixel tolerance. Check the returned mode and `gpuLodDiagnostics`. When shadows are needed, pick a combined path verified in the [mode matrix](../../architecture/static-renderer-passes.md). GPU mesh LOD changes the geometry detail of resident assets. World HLOD changes which regional representation is resident and drawn.

## World streaming and terrain

Open a version 1 catalog with `await openTerraWorldPack(new URL('./world.json', location.href))`, then pass the returned provider to [stream-world.ts](../code/stream-world.ts). Serve binary blocks with HTTP `206 Partial Content` and `Content-Range`. For cross-origin hosting expose `Content-Range` to the browser. For an offline proof of selection, run [world-cut.ts](../code/world-cut.ts). It uses a one-parent catalog and checks the desired and drawable sets before connecting the loader. The app provides the same camera to selection and rendering. The pack provides stable IDs, geometric error, world bounds, local origins, payloads and parent/child coverage. For external sources such as OGC tiles, write a provider or conversion layer for the supported input. Preserve attribution separately in the application.

Use a positive split threshold above the merge threshold to create hysteresis. Keep visual, collision and simulation demand separate. Use logical CPU/GPU charges and per-frame upload and load budgets. Coarse coverage stays while finer geometry is pending. Check camera width and height units, forward direction, bound placement and local origin before changing thresholds to fix inverted detail. For terrain use the terrain module with streamed height data, or the clipmap and draw API for explicit GPU terrain integration.

**Verify** — Run the same viewpoint sequence after warm-up and after cold start. Record desired levels through a separate `TerraWorldHierarchy` probe using the same camera, readiness through load/integration instrumentation, and actual coverage through `world.renderCut`. Report load and draw time separately. Use `TerraWorldResidencyManager.snapshot()` if you own the manager directly. Fly from overhead to street level, turn through a boundary, then retreat. Introduce delay to check that coverage stays intact. Watch resident resources fall after retirement and await world settlement before releasing its renderer.
