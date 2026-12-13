export const garden = /* wgsl */ `
// Defocused droplets and distant pollen. Only the near grains are meshes.
fn bokeh(p: vec2f, radius: f32, softness: f32) -> f32 {
  let cell = floor(p);
  let seed = hash(cell);
  let loc = vec2f(hash(cell-7.),hash(cell+4.));
  let r = length(fract(p)-(.22+.56*loc)) / radius;
  let disk = 1.-smoothstep(.88-softness,1.+softness,r);
  let rim = exp(-abs(r-.82) * 6.);
  return pow(seed,7.) * (.77*disk+.23*rim);
}
@fragment fn radiance(in: Ray) -> @location(0) vec4f {
  let r = normalize(in.dir);
  let t = sky.time;
  let q = in.uv * vec2f(length(sky.right),length(sky.up));
  let p = q + vec2f(.057 * sin(.21*t), .026 * t);
  let rays = vec2f(r.x+r.z*.45,r.y-r.z);
  let veil = clouds(3.*rays + vec2f(.042*t,0.));
  let light = exp(-2.2 * length(q - vec2f(-.51,.44)));
  let streaks = noise(vec2f(18.*(q.x-.43*q.y) + .11*t, .5*q.y));
  var col = vec3f(.0015,.0021,.011) + vec3f(.019,.22,.28) * veil*veil *
    (.27 + 4.*light*(.44+streaks));
  let aperture = bokeh(p*3.1,.22,.23) + .51*bokeh((p+rays*.04)*6.,.15,.42);
  col += vec3f(.038,.43,.45)*aperture*(.35+light);
  let warm = bokeh(15.*(q+vec2f(.021*t,-.041*t)),.104,.33);
  let gold = vec3f(1.,.51,.087);
  col += gold * (.22*warm + .84*bokeh(p*63.,.073,.51)) * (.27+.73*sky.value);
  col += vec3f(.28,.023,.042) * exp(-4.2*length(q))*sky.value;
  col *= 1.-.56*smoothstep(.35,1.5,length(in.uv));
  return vec4f(col,1);
}`;
