# Engine support

The optional `./vfx` entry point plays bounded, additive effects from version 1 recipes. Use [native playback](native-playback.md) for analytic layers with delay, lifetime, curves, orbits and flipbooks. Read the low-level particle and sprite exports in `src/terra/render.ts` when the effect needs a different path.

| Need | Available path | Check before using |
| --- | --- | --- |
| A small number of textured camera-facing sprites | `TerraSpriteLayers.world` with `TerraSprite3D` | Positions follow the frame origin convention. Sprite sizes are render-target pixels. Each item binds a whole texture. |
| A ground ring, fixed plane, or cylindrical glow | `TerraSpriteLayers.worldEffects` with `TerraWorldEffect` | `quad` and `open-cylinder` use a world matrix, depth testing and additive blending. Check quad orientation. |
| Seeded point, sphere, or cone emission | `createTerraParticleEmitter` and `createTerraParticleEmitterSimulation` | Check spawn, lifetime and space in `src/terra/particles/particle-emitter-config.ts`. Keep emission rate and burst timing with the effect owner. |
| Many simulated particles | `createTerraParticleSimulation` and `createTerraParticleCompactor` | Set and enforce capacity before dispatch. Use live counts and indirect draw data where supported. Keep GPU readbacks in diagnostics. |
| GPU billboard drawing | `createTerraParticleBillboardRenderer` | Current appearances are procedural discs with color and radius. Alpha/additive, optional soft-depth fade and optional alpha sorting are supported. For texture atlas sampling or flipbooks on the GPU particle path, check for a dedicated renderer before choosing this path. |
| Existing glTF emitter objects | `createTerraParticleBillboardOwner` / emitter runtime | Reuse the glTF owner if the app already uses that integration. It has its own binding and resource lifecycle. |

A low-count textured layer can use separate `GPUTexture` objects cut from the source atlas at asset preparation time. The GPU particle path needs a textured appearance binding to draw those same atlas tiles at scale. Likewise, persistent ribbons, general sub-emitter graphs, collision responses, and distortion are separate capabilities. Verify implementations before authoring around them.

Place reusable playback and event routing in an optional module. Use an app-specific adapter for confirmed game events and attachment positions. Keep active texture and buffer ownership in the module/app scope that created them. Stop emission first when a loop shuts down and allow its live tail to expire. Release and reuse storage through the owner's normal resource lifecycle.
