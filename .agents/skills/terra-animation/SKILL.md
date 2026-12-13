---
name: terra-animation
description: Import or debug animated Terra GLBs, crossfade clips, evaluate root motion, or render GPU-skinned crowds.
---

# Terra Animation

For missing files or nested transforms, check [asset loading and placement](../../../docs/agent/recipes/assets-and-motion.md) first. For clips, follow [assets and animation](../../../docs/agent/recipes/animation.md). Identify the required animation subset before selecting the renderer path. Start by sampling one clip in isolation. Check root motion and loop seams before changing simulation to compensate for vertical drift.

For crowds use the [crowd plan](../../../docs/agent/plans/crowd-game.md). Measure fixed simulation separately. Reuse packed rows, align full/distant groups to the draw ABI, and encode GPU animation before the drawing pass.
