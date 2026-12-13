import type { GalleryEntry } from './catalog';

interface Brief {
  goal: string;
  api: string;
  recipe: string;
  check: string;
  helper?: string;
}

// Keep handoffs reproducible. Only built-in scene metadata is used, even after opening a local file.
export const briefs: Record<string, Brief> = {
  solar: {
    goal: 'Build a rotating trefoil of 28 metallic strands. Let the user orbit the knot and adjust the key light independently of the camera.',
    api: 'Node.setLocalTRS', recipe: 'light-and-surface',
    check: 'Pause the rotation and change the light angle. Highlights should move while the silhouette stays fixed.',
  },
  caldera: {
    goal: 'Generate volcanic terrain with glowing lava, a dusk sky, cinders and an eruption control. Transfer mesh and texture buffers from a worker. Cancel unfinished generation when navigating away.',
    api: 'TerraStaticGlbRenderer.prepareHdrTarget', recipe: 'light-and-surface',
    check: 'Change eruption strength while paused. Resize the HDR target, then leave while a fresh terrain build is running. Check for stale frames or a live worker.',
  },
  spiral: {
    goal: 'Animate 32,768 stars in a spiral galaxy. Use the same logarithmic spiral for GPU instance poses and three layers of gas. Fly from the halo down to the disc and back.',
    api: 'TerraStaticGlbRenderer.bindSceneInstanceGpuPoses', recipe: 'performance',
    check: 'Change arm spread while paused. Check alignment of dust and stars. Reverse the flight, reset the camera and release both GPU passes without pose readback.',
  },
  cascade: {
    goal: 'Build a five-ball pegboard with aim, score and replay. Use the Terra runtime at a fixed 120 Hz. Map a tap to the board and keep orbit drags separate from throws.',
    api: 'rayPickIndexedMesh', recipe: 'game-systems', helper: 'fixed-step.ts',
    check: 'Replay the same inputs at 30 and 120 display frames per second. Compare scores. Reset during a drop and verify that no old ball can score.',
  },
  wave: {
    goal: 'Animate a wave across a 64 by 64 grid of columns using shared meshes. Adjust wave height without recreating the scene.',
    api: 'Node.setLocalTRS', recipe: 'performance',
    check: 'Set height to zero, then restore it. Inspect the draw count and verify that the same instances survive the change.',
  },
  island: {
    goal: 'Create a small lighthouse island with a daylight control. Drive the emissive lamp and the light falling on the ground separately.',
    api: 'TerraStaticGlbRendererDirectLight', recipe: 'light-and-surface',
    check: 'Freeze the camera. Compare noon and night, checking both the lamp and the nearby surfaces it illuminates.',
  },
  pulse: {
    goal: 'Drive rings of lights from a local audio spectrum with a gain control. Start playback only on a user gesture and keep a procedural fallback.',
    api: 'Node.setLocalTRS', recipe: 'views-and-interaction', helper: 'local-audio.ts',
    check: 'Replace a playing track, pause and reopen the scene. The old track must stay silent and its audio context must be released. Keep local files on the device.',
  },
  drift: {
    goal: 'Create an orbiting field of 2,048 rocky instances. Share geometry, enable GPU frustum culling and screen-space LOD and expose an orbit tilt control.',
    api: 'TerraMixedSceneOptions.gpuLod', recipe: 'performance', helper: 'frame-monitor.ts',
    check: 'Zoom from the belt to a single rock. Verify the reported culling and LOD path and compare complete frame times at a fixed viewport.',
  },
  bloom: {
    goal: 'Arrange 180 petals around a Fibonacci spiral. Model a folded blade with veins, animate the outer petals before the inner ones, then release the pollen. Keep a separate curl control.',
    api: 'Node.setLocalTRS', recipe: 'rendering',
    check: 'Sweep the curl from minimum to maximum. Replay the bloom and inspect the bud from the side. Reset to the open flower and check the framing in portrait.',
  },
  studio: {
    goal: 'Build a procedural orrery and a local GLB viewer. Fit the camera to the new bounds and support orbit, zoom and restoring the procedural scene.',
    api: 'terraFitCameraBounds', recipe: 'assets-and-motion', helper: 'inspect-model.ts',
    check: 'Open a malformed GLB, then a valid one. Resize to portrait and restore the orrery. Keep selected files local and dispose the old scene.',
  },
};

export function agentBrief(entry: GalleryEntry) {
  const { goal, api, recipe, check, helper } = briefs[entry.id];
  const files = [entry.id + '.ts', ...(entry.sources ?? []), 'stage.ts', 'player.ts', 'orbit.ts'];
  const kit = 'node_modules/@realityfork/terra/dist/agent-kit';
  return [
    'Implement ' + entry.title + ' in the current TypeScript app with Terra.',
    goal,
    'Start from the existing canvas, frame loop and disposal path. Use the public exports of the installed @realityfork/terra version.',
    'If this app only has the installed package, skip the gallery source paths. Use the installed recipe and API lookup below.',
    'Reference files in the Terra checkout\n' + files.map(file => '- examples/gallery/' + file).join('\n'),
    'In an app, resolve the following paths from ' + kit +
      '. In the Terra checkout, resolve them from the repository root. Read docs/agent/recipes/' + recipe + '.md and docs/agent/code/rigid-group.ts' +
      (helper ? ' plus docs/agent/code/' + helper : '') + '.',
    'Look up the API\nnode ' + kit + '/setup.mjs --find ' + api +
      '\nIn the Terra checkout, run npm run build and use packages/terra-experimental/dist/agent-kit/setup.mjs instead.',
    'Acceptance check\n' + check,
    'Run the type check and exercise the controls, teardown and remount. Report the browser, backend and any unverified behavior.',
  ].join('\n\n');
}
