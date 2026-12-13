# Terra VFX templates

The [catalog](../assets/templates.json) lists original Terra briefs for shots, auras, shields, ground impacts, slashes, and openings. Each brief compiles to two ready-to-load player recipes. Texture IDs resolve through Terra's original sprite library or PNGs supplied by the brief. Templates, preview art, and the authoring CLI live alongside the skill and stay optional for applications that use the renderer on its own.

From the repository root:

```sh
node --import tsx .agents/skills/terra-vfx/scripts/author.mts catalog
node --import tsx .agents/skills/terra-vfx/scripts/author.mts compile '@mending-aura'
node --import tsx .agents/skills/terra-vfx/scripts/preview.mts '@ember-impact'
```

Build Terra once before opening a preview. For a variation, copy the relevant brief into the application's authoring directory. Give it an app-specific ID, set its concurrency budget and adjust the visual cue. Resolve custom PNG paths relative to the copied brief.

| Template | Trigger and anchor | Core cue |
| --- | --- | --- |
| `@ember-launch` | Confirmed launch, at the muzzle | Short warm ignition |
| `@ember-flight` | Launch and projectile updates, at the current projectile position | Compact moving core |
| `@ember-impact` | Confirmed contact, at the hit point | Flash and heated flipbook |
| `@mending-aura` | Confirmed healing, at the target base | Seal that releases a rising wave |
| `@fractal-aura` | Area activation, at the area center | Branches, runes and a rising helix |
| `@ward-hit` | Blocked hit, at the contact point | Brief shield fracture |
| `@rift-open` | Teleport activation, at the portal footprint | Portal boundary and activation flash |
| `@phase-break` | Surface contact, at the impact point | Expansion along a horizontal surface |
| `@crescent-sweep` | Confirmed swing, at the attack anchor | Swept view-facing slash |
| `@storm-mark` | Floor strike, at the contact point | Floor-bound crack and shockwave |
| `@tide-contact` | Water contact, at the water plane | Stylized crest and expanding ripple |

## Compose a complete shot

Use the `ember-shot` family as three independent recipes. On launch, spawn the muzzle and the flight core with separate handles. Update the flight handle using `move(handle, position)` from the game's authoritative projectile. The sample core lasts 0.8 s. Set that window to cover the game's maximum visual flight interval or supply an app-owned sustained projectile representation. On a confirmed hit, cancel the flight handle and spawn impact at the reported contact. On a miss or cancellation, retire the flight without publishing a hit. For an airborne hit, omit the impact's `surface-ring` layer in that variant. Any residual trail has its own expiry. Observe the result with simultaneous shots at different ages.

See [effect timing and techniques](effect-techniques.md) for composing a new effect and [native playback](native-playback.md) for integration.
