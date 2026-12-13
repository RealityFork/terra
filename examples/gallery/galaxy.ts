// The same winding law drives the GPU pose stream and the emitting gas.
export const winding = /* wgsl */ `
fn windingAt(d: f32, t: f32) -> f32 {
  return 3.65 * log(.19 + d) + .086 * t;
}
`;

export const galaxy = /* wgsl */ `${winding}
fn distantStars(q: vec2f, scale: f32) -> vec3f {
  let p = q * scale;
  let cell = floor(p);
  let seed = hash(cell);
  let offset = vec2f(hash(cell+4.), hash(cell-3.));
  let local = fract(p) - (.1 + .8 * offset);
  let r = length(local);
  let power = pow(seed, 15.);
  let color = mix(vec3f(.28,.55,1.),vec3f(1.,.72,.44),hash(cell+14.));
  let point = exp(-r*r*760.) + .085 * exp(-26.*r);
  let cross = exp(-r * 16.) * exp(-min(abs(local.x),abs(local.y))*114.);
  return color * power * (point + 2.2 * cross * smoothstep(.994,1.,seed));
}

fn nebula(p: vec2f, layer: f32) -> vec3f {
  let d = length(p) / 6.4;
  let angle = atan2(p.y,p.x) - windingAt(d, sky.time);
  let rot = sky.time * .086;
  let q = mat2x2f(cos(rot),-sin(rot),sin(rot),cos(rot)) * p;
  // Warp narrow lanes at several spatial scales, anchored to the rotating disc.
  let a = clouds(q*1.1 + layer);
  let b = clouds(q*4.6 + 2.4*a);
  let c = noise(q*39. + 3.*b);
  let dust = .56*a + .32*b + .12*c;
  let twist = angle*3. + (a-.5)*1.8 + (b-.5)*.8;
  let width = 1. + 3.7*sky.value;
  let arm = exp((cos(twist)-1.) * 6. / width);
  let lane = exp((cos(twist+.46)-1.) * 15. / width);
  let pink = pow(max(.0,b + .34*c - .36),5.) * 4.;
  let gradient = smoothstep(.048,.48,d);
  let hue = mix(vec3f(1.6,.59,.19),vec3f(.034,.32,1.48),gradient);
  let stars = hue * (.022 + 9.*pow(dust,5.)) + vec3f(3.4,.046,.16)*pink;
  let disk = (.12 + 1.44*arm) * (1.-smoothstep(.66,1.14,d));
  let extinction = exp(-(lane + .22) * smoothstep(.31,.67,1.-dust)*7.);
  let core = vec3f(1.4,.49,.136) * exp(-d*7.);
  return (disk*stars + core) * extinction;
}

@fragment fn radiance(in: Ray) -> @location(0) vec4f {
  let r = normalize(in.dir);
  let eye = sky.eye;
  let bg = clouds(r.xy * 5. + r.z * 3.);
  let deep = vec3f(.001,.002,.009) + vec3f(.031,.013,.067)*bg*bg*bg;
  let uv = r.xy / (1. + abs(r.z));
  var col = deep * .58 + .84*distantStars(uv,178.) +
    .5*distantStars(uv,340.) + 3.7*distantStars(uv,37.);
  let closest = -dot(eye,r);
  let delta = eye + r * closest;
  let radius = length(delta);
  let thickness = .24 + .42*exp(-radius*.77);
  // Integrate three strata. Near edge-on the closest point keeps the path
  // bounded as the camera passes into the disc.
  let along = clamp(-delta.y*r.y / (.0025+r.y*r.y),-8.,8.);
  let mid = closest + along;
  let span = thickness / max(.06,abs(r.y));
  var gas = vec3f(0);
  for (var i = -1; i <= 1; i++) {
    let t = mid + span*.48*f32(i);
    let p = eye + r*t;
    let h = p.y/thickness;
    let weight = exp(-3.*h*h) * smoothstep(.0,.41,t);
    if (weight > .001 && dot(p.xz,p.xz) < 56.) {
      gas += nebula(p.xz,f32(i)*.27) * weight;
    }
  }
  let dust = clouds(delta.xz * 4. + delta.y * 1.7);
  let absorption = mix(.13,1.,smoothstep(.2,.68,dust + abs(delta.y)*.71));
  let glow = vec3f(1.,.34,.056) * 3.2 * exp(-radius*3.1) * absorption +
    vec3f(1.,.82,.52) * 17. * exp(-radius*12.);
  let beam = 2.2 * exp(-abs(dot(delta,normalize(sky.up)))*81. - radius*1.1);
  col += (glow + beam * vec3f(1.,.56,.29)) * smoothstep(0.,1.,closest);
  col += gas * .64;
  col *= 1. - .31 * smoothstep(.3,1.7,length(in.uv));
  return vec4f(col,1);
}`;
