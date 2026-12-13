# Game systems

## Walk and jump on a mesh

Build a static collider once with `createTerraStaticCollision(positions, indices)`. Supply triangles in the controller's world space. Spawn the capsule with its feet just above a known floor. Install [keyboard-character.ts](../code/keyboard-character.ts) with the session, a keyboard event target such as `window`, and the controller. The example uses game-world X/Z axes. For camera-relative controls rotate the input by camera yaw before stepping. Render from `controller.state.feet`, applying the mesh's pivot offset once. If the App already owns the keyboard module, pass its existing input and handle into the character module. Module IDs are unique across the App.

**Check** — Hold forward while tapping jump on a frame with multiple fixed ticks. Movement should continue through every tick and jump should fire once. `consumeFixed()` drains the whole edge set. If several actions share the keyboard, consume once in an input owner and distribute one snapshot. Blur the window while a key is held and check that movement stops.

## Push a prop with physics

Let the physics backend own the body's transform. Write impulses or kinematic targets from gameplay, then step the backend in `createPhysicsModule({ step, extract })`. Order commands and simulation explicitly if both live in fixed. Capture previous and current body poses at the tick, then interpolate for display in extract. On teleport, initialize both poses to the destination. Use the current pose when paused.

**Check** — Push the same crate at two display rates with identical fixed input. The final simulated pose should match. Record its pose before and after rendering to catch accidental writes from interpolation.

## Turn a hit into one defeat

Use [confirmed-hit.ts](../code/confirmed-hit.ts) when two attackers can hit the same target in a tick. Queue damage against the session. Recheck the generation-bearing entity in the command, remove it on lethal damage, then publish the copied impact position. Subscribe the score or VFX owner to the channel. The visual callback can run after the entity is gone. A game that retains corpses can use an explicit dead state and guard the same transition.

**Check** — Queue two lethal hits. Expect one removal and one event. Destroy the victim, reuse its slot and deliver an older queued hit. The replacement must keep its health.

## Spawn a wave and separate its neighbors

Store wave start, cadence, formation size and max count as data. In fixed, advance an integer spawn serial and queue the due formation against the session. Give each actor a stable generation-bearing handle. For local avoidance, bucket current positions by `floor(x / cellSize), floor(z / cellSize)`. With a cell at least as large as the maximum interaction radius, inspect its 3 × 3 neighborhood. Compute steering from the same position snapshot and write movement in a second pass. Use a stable actor ID for tie breaks when deterministic replay matters.

**Check** — Compare grid neighbors against a brute-force radius check on a small crowd, including negative coordinates and actors straddling a cell boundary. Measure candidate pairs at the busy center as well as at spawn. A single overloaded cell can still cost quadratic time.

## Publish only changed entities

Create a Terra ECS module with `simulate`, `read` and a presentation adapter. After installation, `bind(entity, presentationId)` schedules the initial creation. In the system that changes visible data call `markDirty(entity)`. The bridge extracts the latest state and flushes one batch. It observes entity destruction and removes the old binding. If interpolation changes on display-only frames, mark the moving subset on those frames too. Leave static scenery out of that list.

**Check** — Move one actor twice before extraction, destroy another and leave ten at rest. Inspect the presentation batch for one final update, one removal and no writes for stationary actors.

## Replace a pending asset request

Start `scope.task({ key, run, apply, release, onError })` with a stable key for a replaceable request such as a selected portrait. Pass its signal to the loader. Return prepared data from `run` and install it synchronously in `apply` during collect. On replacement, the old task releases its held result. Clear any borrowed display reference that points to the retiring object. To keep old art visible until the replacement succeeds, retain a separate display-owned reference through your asset store, with its own release.

**Check** — Delay selection A, request B and complete B first. Only B should publish. Closing the scope and then completing A should release both results exactly once. The [runtime contract](../../terra-runtime.md) gives the boundary rules.
