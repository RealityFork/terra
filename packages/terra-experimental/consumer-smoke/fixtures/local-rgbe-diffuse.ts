/**
 * Load a caller-selected Radiance HDR file into an existing public renderer.
 * The host owns the file picker, renderer, redraw loop and disposal.
 */
import {
  projectTerraRgbeDiffuseEnvironment,
  type TerraStaticGlbRenderer,
} from '@realityfork/terra';

const MAX_HDR_BYTES = 16 * 1024 * 1024;
const MAX_HDR_PIXELS = 1_048_576;

export async function applyLocalRgbeDiffuse(
  renderer: TerraStaticGlbRenderer,
  file: Blob,
  yawRadians = 0,
): Promise<void> {
  if (!(file instanceof Blob) || file.size <= 0 || file.size > MAX_HDR_BYTES) {
    throw new RangeError('Select an HDR file of 1 byte to 16 MiB.');
  }
  const bytes = await file.arrayBuffer();
  if (bytes.byteLength !== file.size) throw new Error('HDR file changed size while being read.');
  // Decode and SH projection are synchronous CPU work; interactive hosts can
  // project in a Worker, then send coefficients back to the renderer owner.
  const environment = projectTerraRgbeDiffuseEnvironment(bytes, {
    yawRadians,
    limits: { maxInputBytes: MAX_HDR_BYTES, maxPixels: MAX_HDR_PIXELS },
  });
  await renderer.setDiffuseEnvironmentSH(environment.coefficients);
}

/*
After selecting an .hdr File in a browser:
  await applyLocalRgbeDiffuse(renderer, file);
  renderer.render(frame);
To turn it off:
  await renderer.setDiffuseEnvironmentSH(null);
  renderer.render(frame);

Serialize successive file selections in the host to define which one wins.
This updates diffuse IBL only. RGBE, orientation and material limitations are
documented in the package README. A failed decode/setter preserves the current
environment; dispose the renderer when the host is finished.
*/
