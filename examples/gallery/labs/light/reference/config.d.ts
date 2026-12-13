export const CONFIG: {
  world: { floorY: number; wallZ: number; coveRadius: number };
  camera: { fov: number };
  orb: { radius: number; shieldRadius: number; emissive: number };
  light: { spot: { position: number[]; target: number[]; intensity: number; angle: number } };
  post: { bloomStrength: number; bloomThreshold: number };
};
