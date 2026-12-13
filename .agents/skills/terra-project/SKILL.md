---
name: terra-project
description: Start or extend a 3D application using @realityfork/terra, choose public APIs for a new feature, or plan a change that spans rendering, animation, gameplay, VFX and performance. Use for vague or multi-part Terra requests. For one known subsystem use its focused Terra skill directly.
---

# Build a Terra feature

For an existing Three.js, React Three Fiber, PixiJS or @pixi/3d port, start with [terra-migration](../terra-migration/SKILL.md).

1. Use [API lookup](../../../docs/agent/index.md#find-a-public-api) for the installed version, public import, declaration and examples. In [an existing app](../../../docs/agent/scenarios.md#extend-an-existing-application) identify the frame owner and renderer mode before borrowing or replacing either.
2. Translate the request into one observable action, the expected frame or state, and a failure case. Check [scenarios](../../../docs/agent/scenarios.md) for a close match. If there is none, compose two [recipes](../../../docs/agent/index.md#task-map) around that action. Ask only when the choice affects the outcome and the code cannot resolve it.
3. Pick one vertical slice. Start a viewer with render only. Add runtime for scheduled work, ECS for large related sets, or streaming for independent region lifetimes. Open only the selected plan, recipe and example. Check types against the target installation.
4. Implement the shortest path to a visible result. Keep an existing renderer and scheduler alive across UI changes. Register cleanup when allocating resources. Record any assumptions about assets, target hardware and input.
5. Exercise the action twice, including disposal or re-entry. For a rendering path, inspect the frame and its diagnostics. For a simulation, assert the state transition at a fixed step. For performance claims use the [capture protocol](../../../docs/agent/recipes/performance.md).
6. Report files changed, how to reproduce, observed results and unverified devices or fallbacks. If a capability is missing, identify the exact gap in the installed contract before proposing an engine change.
