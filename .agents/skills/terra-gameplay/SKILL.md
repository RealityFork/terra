---
name: terra-gameplay
description: Build Terra gameplay with fixed-step runtime, Terra ECS, collision, input, events, and scoped restarts.
---

# Terra Gameplay

Use the [playable pickup round](../../../docs/agent/plans/small-game.md#play-a-round) for a new game and the [gameplay recipe](../../../docs/agent/recipes/gameplay.md) for one system. Decide who owns each transform. Use fixed for simulation, commands for structural edits and extract for derived render state. Treat the renderer, input, and physics backend as explicit dependencies.

A character should have one fixed step owner. The pickup round calls `player.step` itself. The [keyboard helper](../../../docs/agent/code/keyboard-character.ts) installs a module that steps it for you.

Use ordinary objects when the task only has a few actors. Use Terra ECS when common systems process many entities. Prove movement and one state transition with manual stepping, then test session reset in the real app.
