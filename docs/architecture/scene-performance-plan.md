# Profiling repeated geometry

First decide which data crosses the CPU–GPU boundary each frame. A change to instance uploads, a change to the simulation and a change to geometry detail answer different performance questions. Use the [capture protocol](../agent/recipes/performance.md) to record the backend, frame statistics and the exact configuration.

## Choose a workload

| Question | Starting point | What to keep fixed |
| --- | --- | --- |
| What does simulation cost? | [Kinetic Foundry](../../examples/gallery/labs/simulation-lab/foundry-particles.ts) and its [compute shader](../../examples/gallery/labs/simulation-lab/foundry-particles.wgsl) | Body count, time step, initial poses, contact order and solver iterations |
| How does geometry scale? | [Kinetic Meteorites](../../examples/gallery/labs/simulation-lab/foundry-nanite.ts) | Source mesh, projected size, camera path, error tolerance and visible instances |
| What happens when poses originate in JavaScript? | [Music stage](../../examples/gallery/labs/light/music-stage.ts) | Audio interval, choreography, lighting, background effects and resolution |

## Isolate the bottleneck

1. Replay a fixed sequence of poses at the same camera positions. Measure CPU preparation, [instance changes](../../src/terra/renderer/static/static-renderer-mixed-scene.ts), uploaded bytes and rendering separately. Compare a static frame, one dirty instance and all instances moving.
2. Run the live simulation. Record any GPU readback, its frequency and wait time. A wait for mapped data can include queued compute work. Summing that wait with GPU duration double-counts the overlapped portion.
3. For GPU LOD, inspect source triangles, submitted triangles, selected levels and any fallback reason. Validate the silhouette, normals and shadows at transitions. A small object can cost little to draw even at full detail. Include camera positions where simplification has a visible effect.
4. Vary one dimension at a time. Include low counts to expose fixed costs and high counts to reveal scaling. When comparing ways of moving data, report GPU-resident simulation and CPU-supplied transforms separately.

## Report results

Include the exact commit, browser, adapter, canvas resolution, warm-up, sample duration and number of trials. Report full frame intervals in milliseconds together with FPS. Distinguish CPU work, GPU timing queries and presentation pacing. Keep capped video capture separate from timing runs. Publish the runnable input, configuration and sanitized measurements alongside any comparison.
