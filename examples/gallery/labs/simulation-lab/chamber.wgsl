struct View {
  clip: mat4x4f,
  eyeTime: vec4f,
  grid: vec4f,
  right: vec4f,
  up: vec4f,
}
@group(0) @binding(0) var<uniform> cam: View;
@group(0) @binding(1) var<storage, read> field: array<vec4f>;
@group(0) @binding(2) var<storage, read> tracers: array<vec4f>;

fn water(p: vec2i) -> vec4f {
  let i = clamp(p, vec2i(0), vec2i(cam.grid.xy) - 1);
  return field[u32(i.x) + u32(i.y) * u32(cam.grid.x)];
}
fn corners(i: u32) -> vec2f {
  return array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(-1,1),
    vec2f(-1,1),vec2f(1,-1),vec2f(1,1))[i];
}
fn tiles(p: vec2f) -> vec3f {
  let f = abs(fract(p * 2.) - .5);
  let grout = smoothstep(.482,.498,max(f.x,f.y));
  let lane = 1. - smoothstep(.04,.052,abs(abs(p.y) - 1.5));
  let tile = mix(vec3f(.62,.85,.85),vec3f(.014,.19,.28),lane);
  return tile * (1. - .48 * grout);
}

struct Floor {
  @builtin(position) clip: vec4f,
  @location(0) point: vec2f,
}
@vertex fn floorVertex(@builtin(vertex_index) i: u32) -> Floor {
  let p = corners(i) * 70.;
  return Floor(cam.clip * vec4f(p.x,-.008,p.y,1), p);
}
@fragment fn floorColor(in: Floor) -> @location(0) vec4f {
  let p = in.point;
  let d = abs(p) - vec2f(4.85,2.48);
  let edge = length(max(vec2f(0), d));
  let studio = vec3f(.003,.009,.023) + vec3f(.023,.077,.111) * exp(-.02 * dot(p,p)) *
    (1.-.94*exp(-2.*edge));
  let plate = tiles(p) * (.58 + .14 * sin(p.x));
  return vec4f(select(studio, plate, all(d < vec2f(0))),1);
}

struct Surface {
  @builtin(position) clip: vec4f,
  @location(0) point: vec3f,
  @location(1) normal: vec3f,
  @location(2) flow: vec4f,
  @location(3) @interpolate(flat) side: u32,
}
@vertex fn waterVertex(@builtin(vertex_index) id: u32) -> Surface {
  let n = vec2u(cam.grid.xy);
  var p = vec2u(id % n.x, id / n.x);
  var normal = vec3f(0,1,0);
  let side = id >= n.x * n.y;
  if (side) {
    let edge = (id - n.x * n.y) / 2u;
    if (edge < 2u * n.x) {
      p = vec2u(edge % n.x, select(0u,n.y-1u, edge >= n.x));
      normal = vec3f(0,0,select(-1.,1.,edge >= n.x));
    } else {
      let x = edge - 2u * n.x;
      p = vec2u(select(0u,n.x-1u, x >= n.y), x % n.y);
      normal = vec3f(select(-1.,1.,x >= n.y),0,0);
    }
  } else {
    let i = vec2i(p);
    let dh = vec2f(water(i-vec2i(1,0)).x - water(i+vec2i(1,0)).x,
                   water(i-vec2i(0,1)).x - water(i+vec2i(0,1)).x);
    let slope = dh * (cam.grid.xy - 1.) / (4. * cam.grid.zw);
    normal = normalize(vec3f(slope.x,1,slope.y));
  }
  let u = water(vec2i(p));
  let xz = (2. * vec2f(p) / (cam.grid.xy - 1.) - 1.) * cam.grid.zw;
  let world = vec3f(xz.x,select(u.x,0.,side && id%2u==1u),xz.y);
  return Surface(cam.clip * vec4f(world,1),world,normal,u,u32(side));
}

// Crossing capillary waves in world space. Longer waves and all silhouette
// changes come from the depth field. The short waves only bend reflected rays.
fn ripples(p: vec2f, t: f32) -> vec2f {
  let a = p * 11. + 1.2 * sin(p.yx * 7. + t);
  return .027 * sin(a + vec2f(1.7,-2.1)*t)
     + .017 * cos(a.yx * 2.64 + p * 6. - 3.4*t)
     + .009 * sin(p * 67. + a.yx - 5.2*t);
}
fn softbox(r: vec3f) -> vec3f {
  let h = smoothstep(-.05,.72,r.y);
  let sky = mix(vec3f(.008,.025,.06),vec3f(.39,.8,1.42),h);
  let window = exp(-34.*abs(r.y-.57)) * smoothstep(.24,.91,-r.z) *
    (.16 + .84 * smoothstep(.45,.55,sin(r.x*8.)));
  let strip = exp(-50.*abs(r.x+.46)) * smoothstep(.2,.6,r.y);
  let sun = max(0.,dot(r,normalize(vec3f(-.72,.59,-.84))));
  return sky + vec3f(8.,12.,16.) * (window + strip) +
    vec3f(1.,.79,.52) * (110.*pow(sun,420.) + 5.*pow(sun,26.));
}
fn caustic(p: vec2f, t: f32) -> f32 {
  var q = p * 5.;
  for (var i = 0; i < 3; i++) {
    q = mat2x2f(.8,.6,-.6,.8) * q + .83 * sin(q.yx * 1.2 + t * .68 + f32(i));
  }
  let f = sin(q.x + t*.35) + .77*cos(q.y - t*.41);
  return 1.8 * exp(-9. * abs(f)) + .66 * exp(-4. * abs(sin(q.y - q.x * .66 + t)));
}

@fragment fn waterColor(s: Surface) -> @location(0) vec4f {
  let time = cam.eyeTime.w;
  let p = s.point;
  let eye = normalize(cam.eyeTime.xyz - p);
  let flow = s.flow;
  let v = flow.yz / max(flow.x,.01);
  let uv = p.xz - v * .06;
  let small = ripples(uv,time) * (.64 + .32 * length(v) + flow.w);
  var n = normalize(s.normal + vec3f(small.x,0,small.y));
  let side = s.side == 1u;
  if (side) { n = s.normal; }
  let fresnel = .021 + .979 * pow(1. - clamp(dot(eye,n),0.,1.),5.);
  let reflected = softbox(reflect(-eye,n));
  let ray = refract(-eye,n,1./1.333);
  let path = min(7.,p.y / max(.035,-ray.y));
  let bottom = p.xz + ray.xz * path;
  let hit = cam.grid.zw - abs(bottom);
  let shadow = smoothstep(-.1,.38,min(hit.x,hit.y));
  let focus = caustic(bottom + small,time);
  let bed = tiles(bottom) * shadow * (.53 + focus);
  let transmittance = exp(-vec3f(2.92,.84,.42) * path);
  let scatter = vec3f(.002,.127,.225) * (.59 + flow.x * .57);
  var col = mix(scatter,bed,transmittance);
  if (side) {
    let depth = flow.x - p.y;
    let shafts = caustic(p.xz + p.y * vec2f(.22,.52),time);
    col = col * .65 + vec3f(.003,.32,.38) * exp(-2.2 * depth) * (.77 + shafts);
    col += vec3f(.76,1.1,1.4) * exp(-120. * depth);
  }
  col = mix(col,reflected,fresnel);
  let edge = cam.grid.zw - abs(p.xz);
  let meniscus = select(exp(-88.*min(edge.x,edge.y)),0.,side);
  let pattern = fract(vec3f(uv.xyx) * vec3f(9.37,11.06,17.63));
  let grain = fract(dot(pattern,pattern.yzx + 37.41)) * 2. - 1.;
  let foam = smoothstep(.18,1.,flow.w * (.91 + .48*grain + 5.*small.x));
  let froth = select(foam,foam * exp(-18.*(flow.x-p.y)),side);
  col = mix(col, vec3f(1.32,1.68,1.78), froth);
  return vec4f(col + vec3f(.18,.48,.62)*meniscus,1);
}

struct Marker {
  @builtin(position) clip: vec4f,
  @location(0) local: vec2f,
  @location(1) speed: f32,
}
@vertex fn markerVertex(@builtin(vertex_index) i: u32, @builtin(instance_index) index: u32) -> Marker {
  let m = tracers[index];
  if (cam.right.w > .5) {
    let spray = tracers[arrayLength(&tracers)/3u + index];
    if (spray.w <= 0.) { return Marker(vec4f(2,2,2,1), vec2f(0),-1.); }
    let st = corners(i);
    let size = (.005 + .009*m.z) * smoothstep(0.,.18,spray.w);
    let pt = spray.xyz + size * (st.x*cam.right.xyz + st.y*cam.up.xyz);
    return Marker(cam.clip*vec4f(pt,1),st,-spray.w);
  }
  let h = water(vec2i(m.xy * (cam.grid.xy-1.) + .5)).x;
  let xz = (m.xy * 2. - 1.) * cam.grid.zw;
  let q = corners(i);
  let world = vec3f(xz.x, h * m.z, xz.y) + .019 * (cam.right.xyz * q.x + cam.up.xyz * q.y);
  return Marker(cam.clip * vec4f(world,1), q, m.w);
}
@fragment fn markerColor(in: Marker) -> @location(0) vec4f {
  if (dot(in.local,in.local) > 1.) { discard; }
  if (in.speed < 0.) { return vec4f(vec3f(.82,1.4,1.83) * (.8+.4*in.local.y),1); }
  return vec4f(mix(vec3f(.02,.31,.73),vec3f(2.4,.74,.1),smoothstep(.2,2.,in.speed)),1);
}
