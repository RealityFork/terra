import { projectDiffuseEnvironmentSH } from '../src/terra/lighting/environment/diffuse-ibl.ts';
import type { TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';

/** Compile-only public API check for the projector's Float64Array result. */
export async function applyProjectedDiffuse(renderer: TerraStaticGlbRenderer, pixels: Float32Array): Promise<void> {
  const environment = projectDiffuseEnvironmentSH(pixels, 1, 1);
  await renderer.setDiffuseEnvironmentSH(environment.coefficients);
}
