# Original Terra art

Build a sprite from an original brief with ImageGen or the native authoring tool for its asset type. If a visual reference is available, extract only the motion, silhouette, and rhythm needed to guide a new design. Use Terra's own art IDs, texture content, and effect data.

## Build the sprite library

1. Pick a semantic role such as soft glow, ring, dense smoke, water splash, shield fragment, or slash. Specify the shape, center/pivot, expected smallest on-screen size, opacity falloff, and whether color is baked or provided by tint. For colored art use color textures with the right GPU format, and keep masks independent of color. Start with neutral tintable sprites.
2. Ask ImageGen for a transparent sprite or grid atlas with generous padding. For a flipbook, require a stable pivot and continuous ordered motion. A static grid of related shapes is an atlas, and cannot serve as a flipbook until continuity is checked.
3. Inspect the actual alpha and the border of every cell. Reject stray art, clipped content, checkerboard pixels and hard fringes. Check the result at the smallest use size and against both dark and light compositions. Align texture alpha and blend mode with the consuming shader.
4. Put source PNGs and atlas metadata under the chosen app's VFX assets, or reuse the optional originals in this skill's `assets/` directory. Use stable semantic IDs, exact frame rectangles, pivot (normalized per frame), and source provenance. Keep color variants in effect parameters when tint suffices. Extract individual textures at build/load time for Terra draw paths that use a whole texture.
5. If a role needs a mesh, shader or audio, author an original equivalent by the appropriate native tool. ImageGen produces raster art. Track meshes, sound and material behavior separately from sprite coverage.

## Use the Terra starter library

[Sprite manifest](../assets/sprites.json) lists six 1024 × 1024 RGBA atlases and their IDs in row-major order. The 256 × 256 cells have transparent gutters. Use `energy.ring-thin` or `energy.spark-cluster` for an upgrade, `elements.flame-lean` and `combat.muzzle-rays` for a projectile, or `magic.portal-ripple` for a portal.

For directional sprites, inspect the source tile before setting its rotation and anchor. The preview shows the generated orientation, which may differ from the prompt. For example, `combat.muzzle-rays` and `combat.muzzle-lobes` face left in the atlas.

Run these commands from the skill directory with Python and Pillow available. The runtime consumes the resulting PNG and does not depend on the tool.

```sh
python scripts/sprites.py extract energy.ring-thin path/to/ring-thin.png
python scripts/sprites.py verify
```

Use [the generation prompts](imagegen-prompts.md) for matching art direction. To pack a replacement source into an existing sheet, run `python scripts/sprites.py pack energy path/to/generated.png`. For an intentionally opaque grayscale source on black, add `--input-mode luminance-mask` to convert intensity into white RGBA with straight alpha. Run verification and inspect the new atlas before publishing it.

For animated impact and cylindrical glow, the [effect texture manifest](../assets/effect-textures.json) describes a nine-frame chronological flipbook and a horizontally wrapping mask. Read [their ImageGen briefs](animated-texture-prompts.md) for the authoring constraints.

## Publish original assets

Give each accepted sprite a semantic ID and document its purpose, dimensions, pivot, and alpha convention. Group art variants only when their visual differences matter in the actual camera. Confirm that all texture IDs resolve when compiling Full and Low, then check the generated art in the assembled effect.
