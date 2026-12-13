import { finiteF32 } from "./static-renderer-draw-model.ts";
import { failStaticRenderer as fail } from "./static-renderer-error.ts";

/** A tapered display cutout between the camera and a local focus point. */
export interface TerraStaticCameraCutout {
  /** Unit axis from the camera, followed by the distance at which the cut ends. */
  readonly axis: ArrayLike<number>;
  /** Initial radius, radius growth per metre, feather width, floor protection height. */
  readonly shape: ArrayLike<number>;
  /** Fraction of pixels removed at the center, from 0 through 1. */
  readonly strength: number;
}

export function packCameraCutout(data: Float32Array, offset: number, cutout: TerraStaticCameraCutout): void {
  if (cutout.axis.length !== 4 || cutout.shape.length !== 4) fail("Camera cutout vectors must have four values");
  for (let i = 0; i < 4; i++) {
    data[offset + i] = finiteF32(cutout.axis[i]!, "camera cutout axis");
    data[offset + 4 + i] = finiteF32(cutout.shape[i]!, "camera cutout shape");
  }
  data[offset + 8] = finiteF32(cutout.strength, "camera cutout strength");
}

const cutoutFragment = /* wgsl */ `
  if (scene.cutoutStrength > 0.0 && input.cutoutCandidate > 0.5) {
    let offset = input.worldPosition - scene.cameraPosition.xyz;
    let along = dot(offset, scene.cutoutAxis.xyz);
    let distance = scene.cutoutAxis.w;
    let normal = input.worldNormal;
    let floor = input.worldPosition.y < scene.cutoutShape.w &&
      normal.y * normal.y > 0.49 * dot(normal, normal);
    if (along > 0.0 && along < distance && !floor) {
      let radius = scene.cutoutShape.x + scene.cutoutShape.y * along;
      let feather = scene.cutoutShape.z;
      let radial = length(offset - scene.cutoutAxis.xyz * along);
      let coverage = (1.0 - smoothstep(radius - feather, radius, radial)) *
        (1.0 - smoothstep(distance - feather, distance, along));
      let pattern = array<u32, 16>(0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
      let pixel = vec2<u32>(input.clipPosition.xy) & vec2<u32>(3u);
      let threshold = (f32(pattern[pixel.x + pixel.y * 4u]) + 0.5) / 16.0;
      if (coverage * scene.cutoutStrength > threshold) { discard; }
    }
  }
`;

/** A batch with no cutout-eligible placements can retain early depth testing. */
export function withoutStaticCameraCutoutDiscard(source: string): string {
  if (!source.includes(cutoutFragment)) fail("Camera cutout fragment is missing");
  return source.replace(cutoutFragment, '');
}

/** Static color shaders share a scene uniform and a spare flag in the model record. */
export function withStaticCameraCutout(shader: string): string {
  const insertAfter = (source: string, marker: string, value: string) => {
    if (source.split(marker).length !== 2) fail("Camera cutout shader seam is missing or ambiguous: " + marker);
    return source.replace(marker, marker + value);
  };
  let source = insertAfter(shader, "  lightRadiance: vec4<f32>,",
    "\n  cutoutAxis: vec4<f32>,\n  cutoutShape: vec4<f32>,\n  cutoutStrength: f32,");
  source = insertAfter(source, "  @location(4) tangentSign: f32,",
    "\n  @location(7) cutoutCandidate: f32,");
  source = insertAfter(source, "  output.tangentSign = input.tangent.w * model.orientation.x;",
    "\n  output.cutoutCandidate = model.orientation.y;");
  const colorReturn = "  return vec4<f32>(linearColor, outputAlpha);";
  if (source.split(colorReturn).length !== 2) fail("Camera cutout color-output seam is missing or ambiguous");
  // Keep the cutout discard after implicit texture derivatives and receiver-plane PCF.
  return source.replace(colorReturn, cutoutFragment + colorReturn);
}
