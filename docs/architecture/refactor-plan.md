# Renderer maintenance guide

Use the [source map](../../src/terra/README.md) to find the module responsible for a change. Keep the public renderer facade small enough to show how preparation, frame encoding and cleanup fit together.

## Follow one resource through its lifetime

1. Define who owns it and which budget pays for it. Inspect the scene before allocating GPU memory. Preserve shared geometry when instances change independently.
2. Prepare a candidate against a specific scene or tile generation. Check the generation again before publication. Cancelled or stale work must release its allocations without replacing the active scene.
3. Decide which [frame passes](static-renderer-passes.md) read the resource. Cover the fallback path and the case where a pass is disabled. Streamed worlds can use separate visibility sets for color and shadows.
4. Retire the resource after all submissions that use it have completed or the device has been lost. Check cancellation, replacement and teardown in addition to the successful frame.

## Preserve package boundaries

- A renderer-only application should work without scheduling a game loop through Terra. Keep runtime and ECS integration in the modules described in the [runtime contract](../terra-runtime.md).
- Exercise the change through a public export in a clean consumer. Use the [release checks](../release-alpha.md) for the installed package and browser paths.
- For changes to batching, culling or detail selection, compare the rendered frame as well as the [performance counters](scene-performance-plan.md). Explain behavior changes and any new capability requirement in the agent recipe that calls the API.
