# World travel and frame time

## Pinpoint a street that stays blurry

Record the selection camera's position, forward vector, vertical FOV, viewport height and the target tile's bounds in one coordinate system. On a repeatable route, log desired detail, readiness and actual draw cut separately. Use [world-cut.ts](../code/world-cut.ts) for the expected coarse → pending → detailed → coarse sequence. If the target never enters the desired cut, inspect its bounds, camera and geometric error. If requested but pending, inspect HTTP ranges, decode failures, dependencies and load budgets. If ready but absent, inspect complete sibling coverage. If the actual leaf draws, inspect its source mesh and texture resolution at the same distance.

**Check** — Approach a roof overhead, enter the street at a grazing angle, turn toward the opposite facade, then retreat. Repeat cold and warm. Log tile IDs and levels at each stop. A tile may stay resident after it leaves the draw cut.

A visual tile becomes ready once its upload succeeds. Use `onTileError(id, error)` to record failures. After a transient failure, `world.retry(id)` clears the reported error and allows the next frame budget to admit the tile while demand continues.

## Prefetch a camera flight without starving the present

Use the world's `prefetch` callback to pass current demands and a few short-horizon camera forecasts to `planTerraWorldPrefetch`. It evaluates future cuts and charges their extra dependencies against separate limits for bytes and resources. Return the speculative demands to the world for admission. On a sharp turn rebuild the forecasts from the new heading. Keep a coarse complete cut drawable during motion.

**Check** — Repeat one flight with prefetch disabled and enabled, then reverse halfway. Compare pending-visible time, peak resident bytes and abandoned loads. Drop the forecast horizon if it crowds out visible improvements.

## Walk across a streaming boundary

A visible tile only proves visual readiness. With a streamed collision adapter include `controller.streamingSource('player')` in world demand. The controller exposes `waitingForCollision` and `missingRegions` for an incomplete sweep and holds the previous pose. For a streamed heightfield use the terrain adapter's own terrain-domain sources for the required base-level samples around the player as well as the view. `heightAt(x, z).complete` tells the caller whether it has an authoritative answer. Keep player identity under the session while regions unload.

**Check** — Delay the next tile and cross the boundary with the camera looking away. The player must stay supported, resume once collision arrives, and retain inventory. Track missing regions separately from an empty collision result.

## Restore changes after a region unload

Keep a session-owned `createRegionStateStore<T>()` keyed by stable logical IDs. Save a changed chest with `save(id, value)`, tombstone a collected pickup with `remove(id)`, then `restore(sourceRecords)` before rebuilding active entities. It overlays records present in the source and clones values. Give newly created persistent objects a separate session registry. Serialize logical changes in the application if they must survive a browser reload.

**Check** — Open a chest, take a pickup, unload the region and load it twice. The chest should stay open and the pickup absent, with fresh runtime handles on each load. Mutating one restored value should not change the stored snapshot.

## Cache terrain as the camera moves

For a heightfield use `createTerraTerrainClipmap` with a stable sample revision. Move the camera through the same grid window and pass the returned mesh to `TerraTerrainDraw.setMesh`. When the clipmap returns the same mesh object, the draw reuses its allocation and skips uploading that object again. When height data changes, increment the revision. For a custom procedural GPU terrain, key a height buffer by snapped window, level and terrain parameters. Run the height compute pass when that key changes, then reuse its values when drawing. Keep time-varying sky and water separate from stable heights.

**Check** — Rotate in place, cross one cell and modify one terrain input. Count actual rebuilds and uploads. A stationary camera with changing time of day should not trigger terrain generation.

## Measure loading and steady frames separately

Mark request start, response complete, decoded asset, ready scene and first submitted visible frame. Timing after submit measures CPU submission. If a benchmark needs GPU completion, take one explicitly labeled queue-completion measurement at startup. For steady frames record wall-frame intervals over the same camera route, plus sampled `cpuTimingStatus` and `gpuTimingStatus`. Record supported timing features, sample coverage, scene population and backing resolution. Cohort cold and warm starts separately.

**Check** — Repeat with the same seed and camera. Compare median and p95 frame intervals, including the rapid pullback that reveals more geometry. Halve backing dimensions at fixed population to test pixel cost. Then halve population at the original resolution to test simulation and draw cost. A null GPU count or time is an unavailable measurement.
