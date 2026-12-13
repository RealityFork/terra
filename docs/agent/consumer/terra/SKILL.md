---
name: terra
description: Migrate Three.js, React Three Fiber, PixiJS or @pixi/3d to Terra, or build, modify, debug or profile a TypeScript app with @realityfork/terra. Use for Terra WebGPU rendering, GLB and material work, runtime and ECS, animation, lighting, VFX, streaming and frame timing.
---

# Use the installed Terra kit

Resolve these paths from the application root. The kit is in `node_modules/@realityfork/terra/dist/agent-kit`. If missing, inspect the app's dependency declaration and lockfile before choosing a version.

For a port from Three.js, React Three Fiber, PixiJS or @pixi/3d, open `.agents/skills/terra-migration/SKILL.md` **inside the installed kit**. Follow the source-specific recipe it links.

1. Locate the app's canvas, scheduler, scene owner and disposal path. For integration choices see “Extend an existing application” in `docs/agent/scenarios.md`.
2. Open `docs/agent/scenarios.md` in the kit for the requested outcome. For one API look up `docs/agent/index.md`. Follow only the relevant recipe, linked skill and TypeScript example. For a request crossing subsystems, start with `.agents/skills/terra-project/SKILL.md` in the kit.
3. Find an export, option or method with `node node_modules/@realityfork/terra/dist/agent-kit/setup.mjs --find pickRay`. Replace `pickRay` with your name or fragment. Resolve returned files from the package root. Use public imports from `from`. For a `member`, check its signature and constraints. Use the class for `static` members and an instance for other methods or properties. Copy examples and local dependencies into app code.
4. Type-check and run the project's checks. Verify the interaction and a failure or remount. State which browser and backend you exercised. For speed claims compare complete frames at matched settings.
