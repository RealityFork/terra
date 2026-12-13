# Effect recipes

Start with the cue in the first column. Add layers with separate lifetimes and tune them under the intended gameplay camera before increasing density. The timings in these recipes are starting values. The library includes playable JSON recipes for [tower upgrade](../assets/recipes/tower-upgrade.json) and [fireball impact](../assets/recipes/fireball-impact.json).

| Effect | Assembly | Keep at low quality |
| --- | --- | --- |
| Heal / tower upgrade | Anchor two expanding quad rings at the ground, spaced about 0.1 s apart. Rise a short additive open-cylinder glow. Send sparse sparks upward on seeded curved paths. Apply upgrade-specific tint at spawn. Fade the aura and let sparks expire over roughly 0.6–0.8 s. | The first ring and one upward cue. |
| Impact / explosion | One sharp contact flash at age zero, an expanding ground or view-facing shockwave, directional sparks along the contact normal, then a broader slower dust or smoke tail. Keep the flash brief and preserve the contact silhouette. | Contact flash and impact direction. |
| Projectile / fireball | On confirmed launch, play a muzzle flash and attach a flight core. Emit the trail by traveled distance with a per-update cap. On confirmed hit, stop the flight emitter, let its trail die, and spawn impact at the supplied position and normal. | The flight core and confirmed contact. |
| Slash / melee arc | Align a crescent quad to the attack plane. Progress angular sweep and opacity by age. Add a brief edge glint and spawn an independent hit layer on confirmed contact. | Distinct sweep direction and contact. |
| Shield / charge | Anchor a sparse shell or rings to the owner. Use separated attack, sustain, and release envelopes. Play a local spark or ripple at the hit position. Use world-aligned planes if an enclosing textured mesh path is unavailable. | Activation, hit position, and the break/release cue. |
| Portal / vortex | Combine two layers rotating at offset phases, an inner glow, and slowly advected particles. Use explicit age for the rotation and fade. Bind the loop to explicit start/stop and retire its residue. | Portal opening silhouette and its transition. |
| Beam / lightning | Drive origin and endpoint from explicit anchors. Start with a bright aligned core and endpoint flash. Add noisy segmented geometry only when attachment and update are stable. Set charge, active, and release durations independently. | Origin, destination, and the active interval. |
| Smoke / water / weather | Use seeded emitters in a bounded volume, slow size/opacity envelopes, and a measured spawn budget. Give water a sharp contact splash distinct from residual droplets. Accumulated trails and bounces require a stateful path. | Environmental coverage or the splash contact. |

A projectile with launch, flight, and impact stages is a useful integration case. The [Terra template library](template-library.md) includes the Ember Shot family. Exercise a miss, a fast hit, a reused projectile handle, and several simultaneous projectiles.

For a gameplay-facing effect, compare output with the effect disabled as well. Its lifecycle must leave gameplay state and timing unchanged. Record the trigger, seed, quality, camera, check result, and any unsupported layer.
