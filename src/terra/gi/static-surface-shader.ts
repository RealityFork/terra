import irradianceShader from './sh.wgsl?raw';

export const STATIC_SURFACE_GI_VERTEX_LAYOUT: GPUVertexBufferLayout = {
  arrayStride: 56,
  attributes: Array.from({length: 7}, (_, i) => ({shaderLocation: 5 + i, offset: i * 8, format: 'float16x4'})),
};

export function composeStaticSurfaceGiShader(source: string): string {
  function after(marker: string, text: string) {
    if (!source.includes(marker)) throw new Error(`Missing surface GI shader insertion point: ${marker}`);
    source = source.replace(marker, marker + '\n' + text);
  }
  function fields(first: number) {
    return Array.from({length: 7}, (_, i) => `  @location(${first + i}) gi${i}: vec4f,`).join('\n');
  }
  after('  @location(4) color: vec4<f32>,', fields(5));
  // The fragment interface reserves 6 for UV1 and 7 for the camera cutout flag.
  // The input buffer still uses locations 5–11, independent of the output locations.
  after('  @location(5) color: vec4<f32>,', fields(8));
  after('  output.uv = input.uv;', Array.from({length: 7}, (_, i) => `  output.gi${i} = input.gi${i};`).join('\n'));
  const component = (i: number) => `input.gi${i >> 2}.${'xyzw'[i & 3]}`;
  const sh = Array.from({length: 9}, (_, i) =>
    `vec4f(${component(i * 3)}, ${component(i * 3 + 1)}, ${component(i * 3 + 2)}, 0.0)`).join(',\n      ');
  const start = source.indexOf('  if (diffuseSh.controls.x > 0.5) {');
  const end = source.indexOf('  let linearColor =', start);
  if (start < 0 || end < 0 || !source.includes('linearRadiance + emissiveLinear')) throw new Error('Missing surface GI lighting insertion point');
  return irradianceShader + '\n' + (source.slice(0, start) + `  let coefficients = array<vec4f, 9>(
      ${sh}
  );
  // The bake already convolved these coefficients with the cosine kernel.
  let irradiance = giEvaluateIrradiance(coefficients, normal);
  let noV = clamp(dot(normal, normalizedView), 0.0, 1.0);
  let f0 = mix(vec3f(0.04), max(baseColorLinear, vec3f(0.0)), metallic);
  // An integrated grazing term avoids treating rough stone as a smooth mirror.
  let f90 = max(vec3f(1.0 - roughness), f0);
  let fresnel = f0 + (f90 - f0) * pow(1.0 - noV, 5.0);
  let diffuseWeight = (vec3f(1.0) - fresnel) * (1.0 - metallic);
  let indirectOnly = shadowLight.direction.w > 1.5;
  linearRadiance = select(linearRadiance, vec3f(0.0), indirectOnly)
    + irradiance * baseColorLinear * diffuseWeight / TERRA_SH_PI;
` + source.slice(end)).replace('linearRadiance + emissiveLinear', 'linearRadiance + select(emissiveLinear, vec3f(0.0), indirectOnly)');
}
