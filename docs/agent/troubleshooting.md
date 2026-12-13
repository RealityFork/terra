# Reproduce before changing the scene

Keep a small failing case. Record package version, import, backend, canvas size and the first exception. Change one variable, replay the same input and prove that the original failure is gone.

## The application cannot find Terra

1. Inspect the nearest package manifest and lockfile. Resolve the package from the application directory, especially in a monorepo. Build the source package before using it from a separate app. Follow the [installation steps](index.md#install-the-version-you-are-documenting).
2. Compare the import to [public entry points](index.md#public-entry-points). For missing WebGPU types check the peer version and TypeScript `types` restrictions.
3. For a missing project skill run the [read-only check](index.md#enable-discovery-in-an-application). If the skill is customized, use the installed guide directly and preserve the local rules.

## The viewport is empty

- Check the first initialization error, secure origin, actual backend and canvas dimensions. A successful adapter request alone does not establish a rendered frame.
- Draw [the procedural first frame](code/first-frame.ts) on a fresh canvas and inspect it. If even the cube fails, isolate adapter, device and presentation first. For an explicit WebGL 2 requirement, see [backend choice](scenarios.md#choose-a-browser-backend).
- If the cube works, restore the requested model with one bounded light. Fit the camera to `getSceneWorldBounds()`, verify a finite nonempty result and recalculate aspect after resizing. For external resources, inspect [the asset recipe](recipes/assets-and-motion.md#load-a-gltf-with-external-buffers-and-images).
- Restore optional passes one at a time. Record actual mode and diagnostics before claiming the requested feature is active. Check portrait and landscape, then unmount and reopen.

## Instances disappear or submit individually

Compare a single known-visible placement, a repeated pair and the full set. Check the primitive count per placement, capacity, shared geometry, materials and winding. Inspect actual batch counts. When using GPU-authored poses, provide conservative bounds and account for the CPU picking limits in [the placement recipe](recipes/assets-and-motion.md#place-a-forest-or-street-of-repeated-props). A missing or null triangle count on a GPU-selected path says nothing about whether the model was visible.

## A lamp looks bright but its surroundings are black

Check whether the surface should glow, cast light or do both. Inspect [emissive values and direct lights](recipes/light-and-surface.md#expose-a-bright-emitter-without-bleaching-the-room). Hold the material constant and move one light around a nearby matte object. Test the actual receiver before adjusting exposure or adding bloom.

## Playback drifts or continues after leaving

Choose the playback clock as the source for camera time. Pause media on visibility changes, invalidate superseded play promises and release the old element, object URL and audio context when replacing a track. The [local audio example](code/local-audio.ts) shows the required ownership. Test a rapid A → B → A switch, a decode error and a return from background.

## An FPS overlay reports a very slow frame after pause

Use [frame monitoring](code/frame-monitor.ts). Reset its window at a pause or visibility change. With raw `createFrameCapture`, call `interrupt()` to retain completed intervals and drop only the interrupted one. Feed frame timestamps 0, 20, 2020 and 2040 ms with an interruption at 20 ms. The two valid intervals are 20 ms each and the expected report is 50 FPS. A CPU callback duration alone cannot establish GPU time. See the [capture protocol](recipes/performance.md#measure-a-repeatable-frame).

## A renderer stops after changing routes

Check for overlapping render loops, a late async completion writing into a replaced canvas, or a stale handle. Invalidate previous work first. Stop the loop, cancel input listeners, await pending submissions, release owned placements before their shared assets, then dispose the renderer. Rebuild device-owned resources after a device loss. Reproduce with two rapid switches, followed by a normal resize and another frame.
