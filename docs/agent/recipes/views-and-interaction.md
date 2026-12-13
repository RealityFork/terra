# Views and interaction

## Select an object on tap

For one static opaque GLB use the [model inspector](../plans/viewer.md#orbit-and-select-parts) to get a hit or clear selection on a miss. For bubbling events on application nodes use [pick-node.ts](../code/pick-node.ts). Retain the inverse of the matrix actually drawn. Pass the canvas content rectangle in CSS pixels and map the nearest hit to a live scene node. The example assumes the canvas itself has no padding or border. Distinguish a drag from a tap with the dispatcher's CSS-pixel threshold. Reset the dispatcher and rebuild the hit map after scene replacement. Detach on unmount.

**Check** — Scroll the page, resize the canvas and tap the same model on a high-DPI screen. Press on the model and release outside. A tap should only reach the intended target. For a masked or deformed mesh, check eligibility of the specialized picking path. The dispatcher's pick callback is synchronous.

## Pick through the correct camera

For a split screen, determine the CSS subrectangle under the cursor first. Select the projection/view and inverse matrix for that subrectangle. Feed both the absolute cursor and rectangle to `createCursorWorldRay`. The ray starts at the unprojected near plane. If reporting distance to the player, measure it from the player to the returned hit point.

**Check** — Show the same object from two different angles. Click its silhouette in each pane, then click the gap between panes. A hit must agree with that pane's depth ordering.

## Draw a portrait or minimap

Use [portrait-view.ts](../code/portrait-view.ts) with an SDR renderer. Draw the secondary camera into a persistent target before sampling it in `sprites.hud`. HUD position is top-left in destination pixels. Fit the secondary camera to its own aspect ratio. For a north-up minimap fix the top-down orientation and translate its center with the player. Refresh a static portrait only when its camera, subject, light or target size changes.

**Check** — Place an asymmetric marker in the secondary scene and turn the main camera. Verify orientation, crop and update cadence. Dispose the old target after the last submission that uses it.

## Hide a flare behind a pillar

Project the light with `projectTerraSprite`. Cull centers outside the viewport or depth range. On an eligible opaque scene cast a normalized `renderer.pickRay` from the camera to the emitter. When the emitter has pickable geometry, accept its matching first hit. For a virtual source compare first-hit distance to source distance from the same ray origin. For a broad light sample its center and a few points across its apparent disc. Fade the optics by the visible fraction. Hide on full coverage before smoothing the reappearance.

**Check** — Move a narrow pillar across the emitter, then behind it. Expect partial coverage at the silhouette, full extinction at the center and no occlusion from the pillar behind the source. Test the source just outside the viewport.

## Pin a marker to a terrain triangle

Build a pick BVH when the terrain mesh or tile revision changes. Use the draw camera to build the ray. Transform it into the same local space as the BVH, restore the hit to world space, and keep that world position as the pin. Use the triangle's barycentric weights to interpolate vertex normals, normalize and apply a small offset along the result. Reproject the stored pin each frame. Use depth-tested world sprites when intervening geometry should hide it.

**Check** — Pick a sloped triangle away from its center and orbit the camera. The pin should track the same spot without a second pick. When comparing hits across differently scaled objects, compare world-space distances.

## Fly a camera to a soundtrack

Use [local-audio.ts](../code/local-audio.ts) for a user-selected track. Call `openLocalAudio(file, onFailure)` and `play()` from the file selection or play gesture. Sample once per frame. Use `seconds` for timeline cues and `bins[Math.round(frequencyHz / binHz)]` within the available range for a frequency band. The frame object and bins are reused. Copy the timestamp and call `bins.slice()` if retaining a history. Pause on hide, ignore stale playback errors and await disposal on replacement.

**Check** — Select a local track, pause, reopen it and navigate away. The playback position should stop while paused, no duplicate sound should play, and the media URL must be revoked.

Keep the shot list in the application as ordered start times, durations, targets and camera poses. With a browser audio element, sample its current playback time after a user gesture starts playback. Find the active shot and evaluate its eased orbit angle, distance and target at that absolute time. Build the Terra camera frame from the sampled pose. A seek can jump directly into a shot. If particles respond to beats, track crossed cue times separately and reset the cue cursor on a seek. In free orbit hand the pose to the controller and give it sole camera ownership.

**Check** — Seek directly to the middle of a shot, compare with uninterrupted playback at the same time, pause, then resume. The pose should agree and seeking must not emit a backlog of beat effects.
