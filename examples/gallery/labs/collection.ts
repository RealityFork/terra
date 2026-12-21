export type Exhibit = {
  id: string;
  title: string;
  detail: string;
  category: string;
  keywords: string;
  text: string;
  page: string;
  poster: string;
  online?: boolean;
};

const exhibits: Exhibit[] = [
  {
    id: 'fourier', title: 'Fourier Resonance', category: 'Effects', detail: '128 FFT bands · 196,608 particles',
    keywords: 'Fourier transform spectrum sound music GPU particles audio Neuroglitch Protocol eclipse halo tide knot seraph butterfly wings wave DNA flower bloom',
    text: 'Watch a black hole unwind into DNA, spread butterfly wings and blossom into a garden. Follow the waves of Neuroglitch Protocol or explore seven shapes at your own pace.',
    page: 'fourier.html', poster: 'previews/fourier.webp',
  },
  {
    id: 'horizon', title: 'Event Horizon', category: 'Effects', detail: 'Gravitational lensing · HDR',
    keywords: 'black hole accretion disk photon ring stars space plasma gravitational lensing procedural shader HDR',
    text: 'Follow a twelve-second approach to a black hole. Tilt the disk and see its far side sweep above the shadow and curl underneath.',
    page: 'horizon.html', poster: 'previews/horizon.webp',
  },
  {
    id: 'kinetic-foundry', title: 'Kinetic Foundry', category: 'Simulation', detail: '60,000 spheres · GPU collisions',
    keywords: 'compute shaders, collisions, particles bubbles gpu physics', text: 'Guide a glowing opal through up to 60,000 spheres. Compare all-pairs GPU collisions with the original WebGPU experiment.',
    page: 'stage.html?demo=kinetic-foundry', poster: 'previews/kinetic-foundry.webp',
  },
  {
    id: 'million', title: 'Million Relics', category: 'Geometry', detail: '1,000,000 knots · Moving lights',
    keywords: 'Nanite Lite culling GPU LOD projectiles flight', text: 'Fly through a million knotted relics. Pause the camera, scrub the flight or switch the moving lights off.',
    page: 'stage.html?demo=million', poster: 'captures/million.jpg',
  },
  {
    id: 'light', title: 'The Light of Terra', category: 'Effects', detail: 'Music choreography · GPU particles',
    keywords: 'GPU particles, music, choreography Neuroglitch Protocol audio music', text: 'Move through a GPU particle cloud, or watch the scene unfold to Neuroglitch Protocol.',
    page: 'light.html', poster: 'previews/light.webp',
  },
  {
    id: 'meteorites', title: 'Kinetic Meteorites', category: 'Simulation', detail: '4,800 triangles per rock · GPU LOD',
    keywords: 'kinetic foundry nanite lite meteors basalt opal gpu physics', text: 'Move the core through a field of faceted meteorites and inspect the GPU level-of-detail counters.',
    page: 'stage.html?demo=kinetic-foundry&render=meteorites', poster: 'captures/meteorites.jpg',
  },
  {
    id: 'black-fairway', title: 'Black Fairway', category: 'Worlds', detail: 'Spectral waves · Bioluminescence',
    keywords: 'water, buoyancy, waves, ocean, moonlight, clouds, ship', text: 'Ride the swells beside a galleon at sunset. Switch to moonlight to see its wake glow from the stern.',
    page: 'black-fairway.html', poster: 'previews/black-fairway.webp',
  },
  {
    id: 'tidal-cell', title: 'Tidal Cell', category: 'Simulation', detail: 'Wave collision · Shallow water',
    keywords: 'fluid simulation, GPU, flow tracers, refraction', text: 'Collide waves in a tiled tank and watch the crests foam. Hold Reveal to follow the current beneath them.',
    page: 'stage.html?demo=tidal-cell', poster: 'previews/tidal-cell.webp',
  },
  {
    id: 'cloudlift', title: 'Cloudlift', category: 'Worlds', detail: 'Sunrise flight · Volumetric clouds',
    keywords: 'volumetric clouds, flight controls', text: 'Follow a red-tipped glider through a ridge of cloud into sunrise. Take the controls and bank between the towers.',
    page: 'stage.html?demo=cloudlift', poster: 'previews/cloudlift.webp',
  },
  {
    id: 'frostgarden', title: 'Frostgarden', category: 'Worlds', detail: 'Snowfall · A lantern maze',
    keywords: 'footprints, snow, lighting', text: 'Walk a generated winter maze with amber and ice-blue lanterns, falling snow crystals, and four lighting presets.',
    page: 'stage.html?demo=frostgarden', poster: 'previews/frostgarden.webp',
  },
  {
    id: 'canopy-atlas', title: 'Canopy Atlas', category: 'Worlds', detail: 'Rainforest · Planetary terrain',
    keywords: 'procedural terrain, caching, level of detail (LOD)', text: 'Explore a procedural rainforest, follow a river tour, and view the planet from orbit.',
    page: 'stage.html?demo=canopy-atlas', poster: 'previews/canopy-atlas.webp',
  },
  {
    id: 'chromatic-ribbons', title: 'Chromatic Ribbons', category: 'Effects', detail: 'Pointer trails · Colour pulses',
    keywords: 'trails, pointer input, VFX', text: 'Pull three luminous tubes through space with the pointer and send a pulse down their strands.',
    page: 'stage.html?demo=chromatic-ribbons', poster: 'previews/chromatic-ribbons.webp',
  },
  {
    id: 'fox-crossing', title: 'Fox Crossing', category: 'Games', detail: 'Timed crossings · Animation',
    keywords: 'skeletal animation, timing, collisions', text: 'Time a dash between timber wagons and lead four foxes across the railway.',
    page: 'stage.html?demo=fox-crossing', poster: 'previews/fox-crossing.webp',
  },
  {
    id: 'gatebreaker', title: 'Gatebreaker', category: 'Games', detail: 'Three waves · ECS and physics',
    keywords: 'ECS, physics, GPU skinning, VFX', text: 'Defend a gate against three waves with Terra ECS, crowd simulation, physics, and VFX.',
    page: 'gatebreaker.html', poster: 'previews/gatebreaker.webp',
  },
  {
    id: 'crowd-clash', title: 'Crowd Clash', category: 'Animation', detail: '6,000 characters · GPU skinning',
    keywords: 'GPU skinning, instancing, frame time, benchmark', text: 'Watch four factions collide in a GPU-skinned crowd of up to 6,000 animated characters.',
    page: 'stage.html?demo=crowd-clash', poster: 'previews/crowd-clash.webp',
  },
  {
    id: 'lookout', title: 'Lookout', category: 'Games', detail: 'Two live cameras · Courier game',
    keywords: 'render targets, secondary cameras, split screen', text: 'Watch two live dock cameras and open the door where the courier arrives.',
    page: 'stage.html?demo=lookout', poster: 'previews/lookout.webp',
  },
  {
    id: 'parcel-switch', title: 'Parcel Switch', category: 'Games', detail: 'Picking · Sort the parcels',
    keywords: 'input, state machine, routing', text: 'Flip the junction to sort eight parcels by colour and symbol before three miss their dock.',
    page: 'stage.html?demo=parcel-switch', poster: 'previews/parcel-switch.webp',
  },
  {
    id: 'keyframes', title: 'Littlest Tokyo', category: 'Animation', detail: 'Animated diorama · Keyframes',
    keywords: 'glTF, keyframe animation', text: 'Scrub an animated glTF diorama.',
    page: 'tokyo.html', poster: 'previews/keyframes.webp',
  },
  {
    id: 'skin', title: 'Relay Runner', category: 'Animation', detail: 'Skeletal motion · Clip blending',
    keywords: 'clip blending, skeletal animation, GPU skinning', text: 'Blend idle, walk, and run on a skinned robot.',
    page: 'runner.html', poster: 'previews/skin.webp',
  },
  {
    id: 'herd', title: 'Animated Foxes', category: 'Animation', detail: 'Animated glTF · Walk and run',
    keywords: 'glTF, skeletal animation, walk and run', text: 'Switch a group of skinned foxes between authored walk and run clips.',
    page: 'stage.html?demo=herd', poster: 'previews/herd.webp',
  },
  {
    id: 'gi', title: 'Global Illumination', category: 'Lighting', detail: 'Sponza · Indirect lighting',
    keywords: 'global illumination, baked indirect light, shadows', text: 'Compare direct light, diffuse GI, and the combined result in Sponza.',
    page: 'stage.html?demo=gi', poster: 'previews/gi.webp',
  },
  {
    id: 'terrain', title: 'Alpine Inversion', category: 'Worlds', detail: 'Swiss Alps · Height fog',
    keywords: 'height fog, terrain, elevation', text: 'Raise a fog layer through Lauterbrunnen Valley and compare its ceiling with a measured terrain cross-section.',
    page: 'stage.html?demo=terrain', poster: 'previews/terrain.webp',
  },
  {
    id: 'city', title: 'City Streaming', category: 'Worlds', detail: 'Helsinki · Online 3D tiles',
    keywords: '3D Tiles, streaming, level of detail (LOD)', text: 'Fly over Helsinki as Terra streams finer 3D tiles from the city’s aerial survey.',
    page: 'stage.html?demo=city', poster: 'previews/city.webp', online: true,
  },
  {
    id: 'terrain-raycast', title: 'Terrain Raycast', category: 'Tools', detail: 'Grand Canyon · Elevation profile',
    keywords: 'raycast, terrain picking, BVH', text: 'Survey two points in the Grand Canyon and trace the elevation profile between them.',
    page: 'stage.html?demo=terrain-raycast', poster: 'previews/terrain-raycast.webp',
  },
  {
    id: 'reflections', title: 'Reflections', category: 'Lighting', detail: 'Planar mirror · Reflected camera',
    keywords: 'planar reflections, mirrors, render targets', text: 'Orbit two scanned sculptures and inspect their motion in a framed planar mirror.',
    page: 'stage.html?demo=reflections', poster: 'previews/reflections.webp',
  },
  {
    id: 'physical-lights', title: 'Physical Lights', category: 'Lighting', detail: 'PBR · Light falloff',
    keywords: 'PBR, lighting, attenuation', text: 'Change a point light’s power and distance over marble, carved wood, and cobblestones.',
    page: 'stage.html?demo=physical-lights', poster: 'previews/physical-lights.webp',
  },
  {
    id: 'spotlight', title: 'Spotlight', category: 'Lighting', detail: 'Light sculpture · Cast shadows',
    keywords: 'spot lighting, shadows, occlusion, bird, swift, light sculpture', text: 'Slide a single spotlight across twelve copper vanes. At just the right angle, their shadows form a swift.',
    page: 'stage.html?demo=spotlight', poster: 'previews/spotlight.webp',
  },
  {
    id: 'lens-flare', title: 'Lens Flare', category: 'Effects', detail: 'Flare · Occlusion',
    keywords: 'occlusion, lens flare, visibility', text: 'Rotate the scene and see the flare fade behind an occluder.',
    page: 'stage.html?demo=lens-flare', poster: 'previews/lens-flare.webp',
  },
  {
    id: 'instancing', title: 'Dynamic Instancing', category: 'Geometry', detail: 'Instancing · Moving light',
    keywords: 'instanced meshes, transforms, lighting', text: 'Send a wave and moving colored light through hundreds of instances.',
    page: 'stage.html?demo=instancing', poster: 'previews/instancing.webp',
  },
  {
    id: 'instance-picking', title: 'Instance Picking', category: 'Tools', detail: 'Pin a tile · CPU picking',
    keywords: 'raycast, picking, BVH, benchmark', text: 'Pin a moving tile, then measure CPU picking across grids of 169 to 1,296 instances.',
    page: 'stage.html?demo=instance-picking', poster: 'previews/instance-picking.webp',
  },
  {
    id: 'camera', title: 'Camera Projection', category: 'Tools', detail: 'Perspective and orthographic',
    keywords: 'perspective, orthographic projection', text: 'Compare equal-sized sculptures at three depths in perspective and orthographic views.',
    page: 'stage.html?demo=camera', poster: 'previews/camera.webp',
  },
  {
    id: 'camera-array', title: 'Camera Array', category: 'Tools', detail: 'Render targets · Three cameras',
    keywords: 'render targets, secondary cameras, frame time, benchmark', text: 'Compare three secondary cameras against a full-resolution overview. Vary their resolution and refresh rate, then measure frame time.',
    page: 'stage.html?demo=camera-array', poster: 'previews/camera-array.webp',
  },
];

export function collection(includeOnline: boolean): Exhibit[] {
  return exhibits.filter(entry => !entry.online || includeOnline);
}

export const exhibitFor = (id: string) => exhibits.find(entry => entry.id === id);
