---
name: terra-vfx
description: Build, tune, or port game visual effects for the Terra engine through agent-authored recipes and original assets. Use for Terra particles, combat VFX, trails, projectiles, bursts, heals, shields, portals, weather, and VFX sprite generation or replacement.
---

# Terra VFX

For a package-only application, use the [native integration recipe](../../../docs/agent/recipes/vfx.md). The authoring CLI and its preview require the Terra source checkout.

Build effects as data and small, reusable effect layers. Use the application's normal event and render path. The agent authors, runs, and checks the effect directly in the project.

1. Find the gameplay trigger, the production camera, and the app's existing VFX owner. Record the cue players must read, the anchor and direction, the duration, and the expected simultaneous instance count.
2. Start from the [Terra template library](references/template-library.md) or write a fresh visual brief. Use [effect timing and techniques](references/effect-techniques.md) to plan the phases, and [agent authoring](references/agent-authoring.md) to compile and preview both quality variants.
3. Check [engine support](references/engine-support.md) before choosing a render path. Prefer explicit-age curves for short effects whose state is a function of age. Use bounded fixed-step simulation for history-dependent motion. Keep gameplay hit detection and event timing in the game. Use the established render origin convention.
4. Reuse an approved original asset by semantic ID. Read [original assets](references/original-assets.md) when creating sprites or replacing external assets. Keep asset identity separate from tint, UV mapping, and render behavior.
5. Implement the recipe at the app's VFX boundary, using its existing effect clock and resource ownership when available. Allocate textures and long-lived buffers once. Cap spawning and concurrent instances. For a shared engine gap, isolate it and state which layer is affected. Verify any simplified implementation in the app before considering it done.
6. Drive the real trigger. Capture the cue at onset, peak, and tail using a fixed camera and seed. Check occlusion, believable scale, readability against bright and dark backgrounds, and repeated triggers with pause/resume. Compare CPU/GPU time and live counts at the expected concurrency when the effect changes the render or simulation workload. Verify expiry, teardown, and any fallback with the same trigger.

Define every reusable template in native Terra data. Record texture IDs, timing, focal cues, and quality budgets alongside the effect.
