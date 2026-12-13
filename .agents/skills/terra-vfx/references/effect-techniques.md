# Timing and techniques for agent-authored Terra effects

## Design the beats before picking sprites

Take the game event, anchor, camera and visual objective from the request. Write a short brief with a dominant silhouette and a focal cue that survives Low. If the user supplies a reference, describe its timing, silhouettes and energy in neutral terms. Author the palette, texture IDs, geometry and timing in Terra from those observations.

| Beat | Visual job | How to author it |
| --- | --- | --- |
| Anticipation | Show where energy gathers | Use a small grounded seal or concentrated core when the game has a wind-up. Place it at the same anchor as the release. |
| Contact or release | Make the event unmistakable | Give the primary cue its shortest, highest-contrast beat. Use a direct contact cue when the game has an immediate trigger. |
| Propagation | Communicate direction, area or motion | Let a leading edge reveal successive sections. Start it during release and let the contact light fade as motion takes over. |
| Residue | End the effect and clear the view | Reduce intensity and detail. Use different tails for small sparks, the main body and residual light. |

For a 0.5 s impact, try contact at 0 s, a broken ring after 0.04 s, fragments after 0.07 s, and a quiet tail after 0.22 s. These are adjustable starting points. In each layer use different slopes for the rise and fade. Keep one dominant beat at a time. When two beats represent the same source, keep their projection, pivot and anchor aligned so the energy appears to pass from one layer to the next.

## Choose the Terra technique by motion

| Need | Use | Check |
| --- | --- | --- |
| Spread along the floor | Ground quad with a radial opacity window | Keep world size stable while the leading edge moves. A visible expanding boundary is appropriate for a shockwave cue. |
| Branches ignite and decay unevenly | Radial mask with a broad feather and `irregularity` | At half speed, varied activation should be visible on both entrance and exit. Keep some branches alive while others fade. Remove a bright duplicate front if it outlines the mask. |
| Symbols light one after another | Angular mask on a grounded seal | Check the join between the first and last sectors. A wider feather and modest irregularity can keep the transition from reading as a cut. |
| Light moves through a volume | Vertical mask on a fixed cylinder with a wrapping texture | Animate the front and back of the light in UV space. Inspect the bottom and top fade and the wrap seam. |
| Silhouette actually changes shape | An ordered flipbook with stable pivot and borders | Play through the frames at the intended size. Check for jumps in the center and use the compiler's texture budget for overlapping instances. |
| Smooth variations of one shape | Scale, opacity and tint curves | Use this for a pulse, glints or residual light. A dissolve or moving front often reads better when the layer size remains steady. |
| A cue follows a moving target | Move a playback handle from the game position | Keep distance-driven trails and collision logic in the owning app or a supported particle path. Confirm the projectile ID before firing an impact cue. |
| Steam, dust or a soft dark cloud | Source-over alpha sprites through an app adapter | An additive glow cannot darken or absorb the scene. Keep priority low and inspect against both backgrounds. |
| Many persistent particles | Seeded emitter and the GPU simulation path | Budget live counts and visibility. Choose a renderer with the needed texture and blending support. |

A billboard is suited to an airborne glint or compact light core. For a floor effect, use the ground block from its first visible frame. For a non-horizontal wall or surface, pass a surface-oriented transform through an adapter with the corresponding render capability. Keep values in engine units and use the camera's actual distance instead of increasing sprite scale until an isolated preview looks large.

## Validate both qualities

1. Compile the brief and verify every texture, cue and budget. Keep the contact, direction and timing in Low. Reduce decorative count, remove overlapping wide glows, or shorten a lingering detail. 
2. Compare onset, handoff and tail at matched times in the live Terra preview. Slow to 0.25× to catch a jump at the transition. Validate against an actual scene background as well as the isolated preview.
3. Trigger an overlap of several copies at different ages in the app. Check projected area, GPU time and resource teardown. The compiler's upper bounds measure submitted layers and distinct textures.
4. If a shape reads as an obvious mask, soften the edge first. Break up its timing with stable irregularity, then turn down any highlighting pass that redraws the edge. If motion looks like uniform stretching, hold the geometry still and move the reveal through it.
