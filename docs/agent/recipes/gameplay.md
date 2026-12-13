# Run gameplay with runtime and Terra ECS

For player control, physics, combat, waves or loading, go directly to the [worked recipes](game-systems.md).

Start with [fixed-step.ts](../code/fixed-step.ts). It runs a small ECS simulation with no canvas, introduces two independently owned sessions, and verifies identical reset behavior. Use the root entry for input, collision and presentation bridges. The [runtime contract](../../terra-runtime.md) explains phases, optional modules and teardown.

## Choose state and ownership

- For a few interactive objects, use ordinary typed state and a fixed system. Use Terra ECS when groups of entities share data and systems. Import it from `@realityfork/terra/ecs` and define data components with `defineTerraComponent`.
- Sample user input in collect or with the input module. Run movement, collision and rules in fixed. For static mesh collision and a walking capsule, create `createTerraStaticCollision`, a `createTerraCharacterController` and its module. For dynamic bodies, `createPhysicsModule` adapts the application's chosen backend. The backend owns dynamic transforms.
- Use `app.command(session, callback)` for structural edits. Use `app.channel(scope, phase)` for confirmed events. Start async asset work in a scope-bound task and apply the result through the task boundary. Keep synchronous callbacks synchronous.
- Extract only changed presentation state. For a mixed-scene renderer, adapt published scene assets with `createTerraSceneInstancePresentation` and bind that to the ECS module. Draw in the render phase using `createTerraRenderModule` when its frame contract matches the renderer mode.
- Keep session-specific components, handles and tasks under the session. Recreate that scope for a restart. The App owns `tickIndex`, simulation time and any fractional fixed-step accumulator across session changes. Reset round timers in the session and use a tick boundary for exact replay comparisons. For a fresh App clock and accumulator, create a fresh App while retaining external services under their own owner. Keep input and long-lived GPU services above the session only when they are shared.

**Verify** — Manually step a stopped app at a known time interval and assert the game state before drawing. Check a spawn and removal boundary, one pause/resume and a full restart. Play at two display rates with the same input sequence to catch render-driven simulation.
