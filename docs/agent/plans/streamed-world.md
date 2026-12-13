# Build a flyable streamed world

**Outcome** — The user can travel through a world larger than the active load budget, with finer nearby detail and coverage during transitions.

1. Render one known tile with a flight camera. Establish coordinate origin, scale and local/global transforms. Write a reproducible near/medium/far camera route, including a descent and retreat.
2. Define a small catalog with one parent and a full set of child tiles. Wire a provider and the optional world module. Follow the [streaming recipe](../recipes/performance.md#world-streaming-and-terrain).
3. Add visual demand from the real camera and optional collision or simulation demand from the player. Budget accepted loads, uploads and resident resources. Keep the parent until the replacement cut covers the view.
4. Scale to the dataset. Check the selected, ready and drawn tile IDs and their levels at each waypoint. Delay a load on purpose, then fly away and return. Verify replacement, lower detail after retreat and eventual eviction.

Use the same waypoint route to check [street detail](../recipes/world-and-frame-time.md#pinpoint-a-street-that-stays-blurry), [collision readiness](../recipes/world-and-frame-time.md#walk-across-a-streaming-boundary) and [restored region state](../recipes/world-and-frame-time.md#restore-changes-after-a-region-unload). Add [prefetch](../recipes/world-and-frame-time.md#prefetch-a-camera-flight-without-starving-the-present) after those checks pass.

**Done when** — Nearby coverage refines after data arrives. High-detail data is released within the configured policy. A failed or delayed tile preserves coarse coverage. Queries report incomplete collision coverage explicitly. Mobile or constrained devices get a measured quality profile if they are a target.
