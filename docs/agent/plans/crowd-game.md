# Build a scene with animated crowds

**Outcome** — Many independent actors share visual assets and animation work. A fixed seed and repeatable view let you measure changes.

1. Run a small cohort with one mesh, one authored clip and one simulation owner. Test spawn, move, defeat and reuse before raising the count. Start from the [small game plan](small-game.md) and [ECS recipe](../recipes/gameplay.md).
2. Measure fixed simulation and render separately. Batch actor presentation by asset and LOD. Keep agent state in ECS and instance data in packed presentation buffers. Select a compact, reusable layout.
3. Follow [animation and crowds](../recipes/animation.md) for the GPU crowd draw path. Share phase buckets where that approximation fits the clip. Add distance geometry LOD only after the base animation and instance capacity are correct.
4. Scale by steps to the requested load. Profile CPU simulation, uploads and GPU passes along the same camera route. Use [performance triage](../recipes/performance.md) to address the measured limit. Compare the same asset set, active units and resolution.

Scale [neighbor queries](../recipes/game-systems.md#spawn-a-wave-and-separate-its-neighbors), [shared animation poses](../recipes/assets-and-motion.md#choose-an-animation-budget-for-a-crowd) and [effect budgets](../recipes/effect-patterns.md#keep-critical-cues-visible-at-capacity) independently, then [measure the combined route](../recipes/world-and-frame-time.md#measure-loading-and-steady-frames-separately).

**Done when** — Counts match intended spawn and removal events. Actors do not pop vertically when switching clips or break their silhouettes on LOD transitions. Report completed-frame p50/p95, GPU pass coverage, start-up time and load, with hardware and resolution.
