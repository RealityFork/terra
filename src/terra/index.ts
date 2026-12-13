/** Terra.js public API, including the optional application adapters. */
export * from './render.ts';
export * from './runtime/index.ts';
export * from './modules/render.ts';
export * from './modules/input.ts';
export * from './modules/presentation.ts';
export { createTerraInstancePresentation, createTerraSceneInstancePresentation,
  type TerraInstancePresentation, type TerraSceneInstancePresentation } from './modules/instance-presentation.ts';
export * from './modules/world.ts';
export * from './modules/world-collision.ts';
export { createTerraStaticCollision, type TerraCapsuleCollision, type TerraCapsuleContact,
  type TerraCapsuleSweep, type TerraCapsuleSweepResult } from './modules/capsule-collision.ts';
export * from './modules/character.ts';
export * from './modules/terrain.ts';
export * from './modules/world-gi.ts';
export * from './modules/region-state.ts';
export * from './modules/simulation.ts';
