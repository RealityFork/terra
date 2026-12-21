import type { Exhibit } from './collection';

export const guides: Record<string, { goal: string; recipe: string; files: string[]; check: string }> = {
  'fourier': {
    goal: 'Map a spectrogram to a WebGPU particle field. Use the audio clock for delayed strands. Use smooth FFT levels for slow folds. Each peak in spectral flux launches a transverse wave and lights its crest. Keep the camera and particle depth independent of these waves. Regenerate the bundled FFT with node scripts/prepare-fourier.mjs and FFmpeg only when changing the recording.',
    recipe: 'vfx.md',
    files: ['fourier/main.ts', 'fourier/score.ts', 'fourier/fft.js', 'fourier/field.ts', 'fourier/field.wgsl', 'fourier/life.wgsl', 'fourier/trails.wgsl', 'common.ts'],
    check: 'In Auto, compare Eclipse at 0:07, DNA at 0:14, Seraph at 0:24 and Bloom at 0:36. Check that the cycle restarts at 0:45. Check that the trails and light shafts move with the grains. Seek back and check the same folds return. Switch forms, mute, resume and exit while the track plays.',
  },
  'horizon': {
    goal: 'Use createTerraStaticGlbRenderer with a custom TerraTerrainDraw in its HDR pass. Project the near side of the disk and curve the far side into the foreground at both limbs. Sample one star field with a signed lens map. Its sign reverses the angular motion of the secondary image. Keep the orbital clock running forward during the camera return.',
    recipe: 'vfx.md',
    files: ['horizon/main.ts', 'horizon/lens.ts', 'horizon/horizon.wgsl', 'common.ts'],
    check: 'Pause and scrub from 0 to 12 seconds. At 6 seconds, check both junctions for an unbroken curl of light. Step with the arrow keys to see stars on either side of the lensing arcs travel in opposite directions. Drag to tilt and roll, zoom with the wheel and double-click to reset. Restart and confirm that the returning camera keeps the gas moving forward.',
  },
  'light': {
    goal: 'Keep free flight separate from the score clock. Load the audio and score on request and synchronize camera cuts to playback time.',
    recipe: 'vfx.md',
    files: ['light/the-light.ts', 'light/light-player.ts', 'light/terra.ts', 'light/terra.wgsl', 'light/music-channel.ts', 'light/music-score.ts', 'light/music-stage.ts', 'light/reference/scenePlayback.js', 'light/reference/swarmSim.js', 'light/reference/dustSimulation.js', 'engine-lab.ts'],
    check: 'Steer without loading the track. Start the soundtrack, seek, change the particle budget, then leave the scene and verify the audio stops.',
  },
  'black-fairway': {
    goal: 'Sample the same spectral waves at the hull and the camera. Bake a shared sky for the water and its reflections, then shade the wake from the foam history.',
    recipe: 'effect-patterns.md',
    files: ['black-fairway/main.ts', 'black-fairway/water.ts', 'black-fairway/sea.wgsl', 'black-fairway/horizon.wgsl', 'black-fairway/camera.ts', 'black-fairway/spectrum.js', 'black-fairway/spray.js'],
    check: 'Try Waterline in a storm. Pause, switch from Sunset to Moonlight and check the same crests glow. Orbit to the stern to see the wake, then resume.',
  },
  'gatebreaker': {
    goal: 'Separate fixed-step movement and impacts from rendering. Use the same ECS session for keyboard input and touch controls.',
    recipe: 'game-systems.md',
    files: ['gatebreaker/main.ts', 'gatebreaker/simulation.ts', 'gatebreaker/physics.ts', 'gatebreaker/presentation.ts', 'gatebreaker/arena.ts', 'gatebreaker/layout.ts', 'gatebreaker/effects.ts', 'exhibit.ts'],
    check: 'Start a wave, hit a prop, pause and resume. Restart and check gate health, active enemies and the charge timer.',
  },
  'crowd-clash': {
    goal: 'Reuse each skinned model and its distant mesh across the two teams. Update crowd transforms without duplicating animation clips.',
    recipe: 'animation.md',
    files: ['crowd-clash.ts', 'crowd-arena.ts', 'crowd-skirmish.ts', 'crowd-fragments.ts', 'exhibit.ts', 'run-history.ts'],
    check: 'Change team sizes, move the camera close to the front line, then restart and inspect visible and defeated counts.',
  },
  'lookout': {
    goal: 'Share the runner and world state between two views. Update the inset camera from the same simulation step as the main camera.',
    recipe: 'views-and-interaction.md',
    files: ['arcade/lookout.ts', 'arcade/controls.ts', 'exhibit.ts', 'common.ts'],
    check: 'Move the courier, check both views, and restart on a narrow screen. Verify that held controls clear when focus changes.',
  },
  'keyframes': {
    goal: 'Load the bundled Tokyo GLB, preserve its credits and sample its keyframes with a single playback clock.',
    recipe: 'assets-and-motion.md',
    files: ['tokyo/main.ts', 'engine-lab.ts'],
    check: 'Watch an animation cycle, orbit the model and inspect the silhouettes after resizing. Check the credits link.',
  },
  'gi': {
    goal: 'Load the Sponza resource set from the offline manifest. Compare direct and bounced light at identical exposure and camera pose.',
    recipe: 'lighting.md',
    files: ['sponza.ts', 'sponza-package.ts', 'light-comparison.ts', 'viewpoint.ts', 'common.ts'],
    check: 'Select the atrium and split comparison. Move the divider across a shadow and verify that the two views stay aligned.',
  },
  'city': {
    goal: 'Only request Helsinki tiles when this online scene opens. Use the local Draco decoder and prioritize visible tiles along the route.',
    recipe: 'world-and-frame-time.md',
    files: ['city.ts', 'city-lod.ts', 'city-flight.ts', 'city-inspection.ts', 'city-light.ts', 'city-trace.ts', 'viewpoint.ts'],
    check: 'Inspect the scene during the flight and leave while tiles are loading. Verify cancellation and preserve the city attribution.',
  },
  'kinetic-foundry': {
    goal: "Follow the simulation dispatches and compare the collision strategies in the compute shaders.", recipe: 'performance.md',
    files: ["simulation-lab/foundry.ts", "simulation-lab/foundry-meteor.ts", "simulation-lab/foundry-nanite.ts", "simulation-lab/foundry.wgsl", "simulation-lab/foundry-hash.wgsl", "simulation-lab/foundry-particles.ts", "simulation-lab/foundry-particles.wgsl", "common.ts"],
    check: "At a fixed particle count, move the core through the cluster. Compare the sphere mesh, analytic spheres and faceted meteorites with the pointer and viewport held steady. Use the opal surface for the geometry comparison.",
  },
  'million': {
    goal: "Preserve the 100 × 100 × 100 grid, 288 × 64 knot mesh and 30-second camera route. Select chunks before submitting the transforms and keep GPU LOD active.", recipe: 'performance.md',
    files: ["million/flight.ts", "million/scene.ts", "million/public-terra.ts", "million/projectiles.ts"],
    check: "Pause the flight. Change the route position, toggle the lights, then restart. Verify that the camera and lights stay synchronized and the frame counters update.",
  },
  'meteorites': {
    goal: "Follow the crater mesh into the GPU LOD selector. Use basalt first, then compare the same poses with opal.", recipe: 'performance.md',
    files: ["simulation-lab/foundry.ts", "simulation-lab/foundry-meteor.ts", "simulation-lab/foundry-nanite.ts", "simulation-lab/foundry.wgsl", "simulation-lab/foundry-hash.wgsl", "simulation-lab/foundry-particles.ts", "simulation-lab/foundry-particles.wgsl", "common.ts"],
    check: "At 2,000 bodies read the LOD counters. Compare the selected and full mesh, then reset the simulation and inspect crater edges.",
  },
  'tidal-cell': {
    goal: "Follow water depth and horizontal momentum through the shallow-water solver. Trace a paddle impulse to the refracted tile floor, foam and flow markers.", recipe: 'vfx.md',
    files: ["simulation-lab/chambers.ts", "simulation-lab/chamber.ts", "simulation-lab/chamber.wgsl", "simulation-lab/compute.ts", "simulation-lab/step.wgsl", "common.ts"],
    check: "Pause on a crest. Hold and release Reveal without advancing the simulation. Change tracer count without resetting the surface. Resume, tap the water and send another wave.",
  },
  'cloudlift': {
    goal: "Trace the autopilot into the chase camera and the ray intersections that clip the cloud march at the wings.", recipe: 'views-and-interaction.md',
    files: ["codevember/cloud-flight.ts", "codevember/cloud-flight.wgsl", "codevember/scenery.ts", "codevember/scenery.wgsl", "common.ts"],
    check: "Fly out of the first fog bank, pass the first gate, bank manually, pause and restart. Check that the autopilot returns.",
  },
  'frostgarden': {
    goal: "Follow movement through the maze and inspect the track data that deforms the snow underfoot.", recipe: 'light-and-surface.md',
    files: ["codevember/winter-maze.ts", "codevember/winter-maze-tracks.ts", "codevember/winter-maze-snow.ts", "codevember/winter-maze-render.ts", "codevember/winter-maze.wgsl", "common.ts"],
    check: "Cross fresh snow, turn around and inspect the tracks in lantern light. Walk the same path again.",
  },
  'canopy-atlas': {
    goal: "Start with the tour and camera options, then inspect which terrain data the cache retains.", recipe: 'world-and-frame-time.md',
    files: ["codevember/canopy-atlas.ts", "codevember/canopy-atlas-cache.ts", "codevember/canopy-atlas-terrain.wgsl", "codevember/canopy-atlas.wgsl", "common.ts"],
    check: "Start a river tour, then visit orbit and return to the canopy. Watch how terrain detail changes over the same region.",
  },
  'chromatic-ribbons': {
    goal: "Start with pointer input and follow its position into the ribbon simulation.", recipe: 'effect-patterns.md',
    files: ["simulation-lab/ribbons.ts", "common.ts"],
    check: "Trace a tight turn with the pointer. Send a pulse and follow it through the bend to the tail.",
  },
  'fox-crossing': {
    goal: "Follow the active fox from its authored idle clip to Run. In railway.ts the signal and the contact check use the same swept intervals.", recipe: 'animation.md',
    files: ["arcade/fox-crossing.ts", "arcade/railway.ts", "common.ts"],
    check: "Call each fox on a clear signal and finish with four across and zero bumps. Restart and call as the wagon approaches to test the collision.",
  },
  'parcel-switch': {
    goal: "Follow the dock picking ray into selectDock. Compare the direction of the junction with the route captured by a parcel.", recipe: 'gameplay.md',
    files: ["parcel-switch.ts", "common.ts"],
    check: "Route the first diamond to its dock. After the second delivery, change the junction after a parcel commits and verify that only the following parcel changes course.",
  },
  'skin': {
    goal: "Follow the gait slider into clip weights and the skinned character draw.", recipe: 'animation.md',
    files: ["skinning-blending/main.ts", "skinning-blending/runner.ts", "skinning-blending/geometry.ts"],
    check: "Move from idle through walk to run. Pause partway through a blend and orbit the runner to inspect the feet.",
  },
  'herd': {
    goal: "Start at mountHerd. Each actor follows an orbit with its own animation time and shares the authored fox model bytes.", recipe: 'animation.md',
    files: ["instances.ts", "common.ts"],
    check: "Switch the group between walk and run, then set animation speed to zero. Inspect the poses from another angle.",
  },
  'terrain': {
    goal: "Follow the fog layer height through the valley camera and terrain draw.", recipe: 'light-and-surface.md',
    files: ["alpine-inversion.ts", "elevation-profile.ts", "common.ts"],
    check: "Raise the fog ceiling while watching the valley floor and the west–east section. Lower density to zero and compare the ridge silhouettes.",
  },
  'terrain-raycast': {
    goal: "Trace the pointer ray into the terrain BVH, then follow the vertical rays that sample the ground between two survey pins.", recipe: 'views-and-interaction.md',
    files: ["terrain.ts", "elevation-profile.ts", "common.ts"],
    check: "Pin a ridge, choose Measure from pin and select the canyon floor. Read the signed grade and the terrain profile, then clear the survey.",
  },
  'reflections': {
    goal: "Follow the mirror pass and the camera reflected across its plane.", recipe: 'light-and-surface.md',
    files: ["lighting.ts", "common.ts"],
    check: "Orbit until the bust and lion overlap in the mirror. Toggle the reflection at that camera position.",
  },
  'physical-lights': {
    goal: "Start in physical. Follow the power and distance controls into the light parameters.", recipe: 'lighting.md',
    files: ["lighting.ts", "common.ts"],
    check: "Pause the sweep. Double the lamp distance at fixed intensity and inspect how the highlight and illumination change on each material.",
  },
  'spotlight': {
    goal: "Build the blades along projector rays, upload the static GLB once and move the light with the frame-local spotWorldMatrix.", recipe: 'lighting.md',
    files: ["shadow-sculpture.ts", "spot-scene.ts", "common.ts"],
    check: "Align the wings, drag the lamp to break the silhouette and recover it. Change view angle and verify mixed-shadow mode throughout.",
  },
  'lens-flare': {
    goal: "Follow the projected source through the visibility check and flare placement.", recipe: 'vfx.md',
    files: ["lighting.ts", "common.ts"],
    check: "Follow the source behind a pier during the automatic sweep. Check that the flare fades and returns as the source clears the edge.",
  },
  'instancing': {
    goal: "Inspect the shared assets, per-instance transformations and the moving lights in mountInstances.", recipe: 'performance.md',
    files: ["instances.ts", "common.ts"],
    check: "Pause the wave, orbit the grid and resume. Compare the shared draw count against the number of visible tiles.",
  },
  'instance-picking': {
    goal: "Follow the pointer ray through the instance loop. The sweep measures just the nearest-hit search.", recipe: 'views-and-interaction.md',
    files: ["instances.ts", "picking-sweep.ts", "run-history.ts", "timing-distribution.ts", "common.ts"],
    check: "Pin a tile, then run the pointer sweep at two grid sizes. Export the CPU search samples and compare p95 with the viewport unchanged.",
  },
  'camera': {
    goal: "Compare the projection matrices while keeping the same camera pose and sculpture sizes.", recipe: 'views-and-interaction.md',
    files: ["cameras.ts", "common.ts"],
    check: "Keep the camera still and switch between perspective and orthographic projection. Compare the relative sizes of the near and distant busts.",
  },
  'camera-array': {
    goal: "Follow the secondary cameras into their render targets. Look at the refresh deadline and the measured frame intervals.", recipe: 'performance.md',
    files: ["cameras.ts", "camera-timing.ts", "run-history.ts", "timing-distribution.ts", "common.ts"],
    check: "Lower the secondary resolution to 50% and refresh to 15 Hz. Run a measurement and compare it with a full-rate run at the same viewport.",
  },
};

export function exhibitBrief(exhibit: Exhibit) {
  const { goal, recipe, files, check } = guides[exhibit.id];
  return [
    'Implement ' + exhibit.title + ' in the current TypeScript app with Terra.',
    exhibit.text + ' ' + goal,
    'If this app only has the installed package, skip the gallery source paths. Read the recipe under node_modules/@realityfork/terra/dist/agent-kit and verify the installed API with setup.mjs --find.',
    'Reference files in the Terra checkout\n' + files.map(file => '- examples/gallery/labs/' + file).join('\n'),
    'Read docs/agent/recipes/' + recipe + ' from the checkout or the installed Terra agent kit. ' +
      'Use public package exports in applications. Some experiments use internal helpers from engine-lab.ts. ' +
      'Explain any unavailable API before proposing an alternative.',
    'Acceptance check\n' + check,
    'Check resize, disposal and remount. Report the browser, backend and any unverified behavior.',
  ].join('\n\n');
}
