---
name: terra-migration
description: Migrate a Three.js, React Three Fiber, PixiJS or @pixi/3d project to Terra. Use for ports, feasibility reviews and incremental renderer replacements that must preserve visuals, animation, interaction or frame time. Exclude unrelated benchmarks and new Terra scenes.
---

# Migrate an existing scene to Terra

Read the source project's manifest, lockfile, entry point and one representative scene. Identify the actual renderer, canvas owner, update loop, input routing, asset loaders and teardown. Check the target version through [Terra API lookup](../../../docs/agent/index.md#find-a-public-api). Use public exports. A migration assessment should name concrete call sites and gaps. When the request is to port code, implement and verify the requested scope.

## Choose a path

- [Three.js and React Three Fiber](../../../docs/agent/recipes/migrate-three.md) covers object hierarchies, glTF, projection, materials, instances and React ownership.
- [PixiJS and @pixi/3d](../../../docs/agent/recipes/migrate-pixi.md) distinguishes a 2D stage, a mixed View3D and earlier 3D plugins. Identify which layers the user wants replaced.
- For a mixed stack, draw the ownership boundary first. Keep the existing UI, simulation and data model unless their replacement is part of the task. Avoid routing a plain Pixi sprite tree through a mesh importer.

## Work in verifiable steps

1. Capture the old scene at a fixed camera, size, pixel ratio, simulation time and input sequence when runnable. Record assets, object counts, backend, color output and important visual effects. If the original cannot run, use available captures or state assertions and label visual parity unverified.
2. Map each feature to a public Terra path, an adapter owned by the application, a retained layer, or an unresolved gap. Explain the cost of a gap before accepting a visible change. Keep the old implementation runnable until comparison is complete.
3. Start with one representative object, the real camera and one action. Follow [host integration](../../../docs/agent/scenarios.md#extend-an-existing-application). Pick one frame owner. A canvas already initialized for another context may need a fresh element. Keep an existing renderer available for rollback on initialization failure.
4. Port the remaining requested features in dependency order. Use the same input data and model detail. Recheck picking, visibility, time units and color after each change. Keep a stable mapping from application IDs to Terra nodes or handles.
5. Replay the baseline. Compare framing, silhouettes, highlights, animated poses and hit targets at two sizes. Pause, resume, unload, remount and trigger one failure. Check for duplicate updates, retained listeners and GPU errors. For speed claims use [matched frame measurements](../../../docs/agent/recipes/performance.md#measure-a-repeatable-frame).
6. Retire the old renderer and dependencies only when the requested replacement is complete and no other consumers remain. Dispose only owned resources. Report the changed paths, remaining dependencies, tested backend, known differences and how to reproduce or revert the switch.
