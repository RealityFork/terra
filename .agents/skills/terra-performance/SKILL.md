---
name: terra-performance
description: Profile Terra CPU and GPU frames, optimize repeated objects or expensive passes, or configure world streaming, terrain LOD and residency.
---

# Terra Performance

For stutter, [separate irregular frames from uneven movement](../../../docs/agent/recipes/performance.md#diagnose-stutter). For many copies of one mesh, start with [repeated geometry](../../../docs/agent/scenarios.md#animate-repeated-geometry). Compare frame intervals, CPU work and supported GPU spans at a fixed workload. Match visibility, resolution, feature flags, and camera route. Pick an optimization for the measured constraint.

For a large world, follow the [streamed world plan](../../../docs/agent/plans/streamed-world.md). Keep spatial demand separate from residency and compare desired, ready and drawn detail at each waypoint. A pending or failed detailed load should preserve coverage.
