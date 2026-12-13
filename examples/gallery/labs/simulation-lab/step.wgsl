struct Settings {
  grid: vec4f, // counts, tank half extents
  force: vec4f, // dt, g, paddle, tilt
  stir: vec4f,
  timing: vec4f,
}
@group(0) @binding(0) var<uniform> cfg: Settings;
@group(0) @binding(1) var<storage, read> field: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4f>;

fn at(p: vec2i) -> u32 { return u32(p.y) * u32(cfg.grid.x) + u32(p.x); }

// Reflect only normal momentum at a wall. The two sides of each interior
// face evaluate exactly the same flux, so a wave redistributes water.
fn wall(p: vec2i) -> vec4f {
  let q = clamp(p, vec2i(0), vec2i(cfg.grid.xy) - 1);
  let u = field[at(q)];
  return vec4f(u.x, select(-u.yz, u.yz, q == p), u.w);
}

fn flux(a: vec4f, b: vec4f, axis: vec2f) -> vec4f {
  let g = cfg.force.y;
  let va = dot(a.yz, axis) / max(a.x, .01);
  let vb = dot(b.yz, axis) / max(b.x, .01);
  let pressure = .5 * g * (a.x * a.x + b.x * b.x);
  let speed = max(abs(va) + sqrt(g * a.x), abs(vb) + sqrt(g * b.x));
  return .5 * (va * a + vb * b + vec4f(0, pressure * axis, 0) - speed * (b - a));
}

@compute @workgroup_size(8, 8)
fn integrate(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= vec2u(cfg.grid.xy))) { return; }
  let p = vec2i(id.xy);
  let delta = 2. * cfg.grid.zw / (cfg.grid.xy - 1.);
  let xz = vec2f(p) * delta - cfg.grid.zw;
  let dt = cfg.force.x;
  let l = wall(p - vec2i(1,0)); let r = wall(p + vec2i(1,0));
  let b = wall(p - vec2i(0,1)); let t = wall(p + vec2i(0,1));
  let u = field[at(p)];
  let ex = vec2f(1,0); let ez = vec2f(0,1);
  let v = u + dt * ((flux(l,u,ex) - flux(u,r,ex)) / delta.x +
                    (flux(b,u,ez) - flux(u,t,ez)) / delta.y);

  let d = xz - cfg.stir.xz;
  let tap = cfg.stir.w * 9. * exp(-dot(d,d) * 7.) * d;
  let wallDistance = cfg.grid.z - abs(xz.x) - .32 * sin(2.5 * xz.y + sign(xz.x));
  let paddle = -sign(xz.x) * cfg.force.z * exp(-wallDistance * wallDistance * .8);
  // Scale forcing down in low gravity so the paddles cannot empty a cell.
  let accel = min(1., cfg.force.y / 9.8) *
    (vec2f(paddle + cfg.force.w, .26 * cfg.force.w * sin(xz.x * 2.)) + tap);
  let h = max(.001, v.x);
  let velocity = (v.yz / h + dt * accel) * (1. - .21 * dt);
  // Keep the combined Courant number below one even at minimum width.
  let cap = max(0., .96 / (dt * (1./delta.x + 1./delta.y)) - sqrt(cfg.force.y * h));
  let speed = length(velocity);
  let momentum = h * velocity * min(1., cap / max(speed,.001));
  let slope = length(.5 * vec2f(r.x-l.x, t.x-b.x) / delta);
  let compression = .5 * ((l.y - r.y) / delta.x + (b.z - t.z) / delta.y);
  let whitecap = smoothstep(.44, 1.65, slope) * smoothstep(.4, 4., compression);
  let foam = clamp(v.w + dt * (whitecap * 8. - 1.75 * v.w), 0., 1.);
  output[at(p)] = vec4f(h, momentum, foam);
}

@compute @workgroup_size(64)
fn trace(@builtin(global_invocation_id) id: vec3u) {
  let capacity = arrayLength(&output) / 3u;
  if (id.x >= capacity) { return; }
  let marker = output[id.x];
  let p = marker.xy * (cfg.grid.xy - 1.);
  let i = vec2i(p);
  let f = fract(p);
  let water = mix(mix(wall(i), wall(i+vec2i(1,0)), f.x),
                  mix(wall(i+vec2i(0,1)), wall(i+vec2i(1,1)), f.x), f.y);
  let velocity = water.yz / max(water.x, .01);
  let next = marker.xy + velocity * cfg.timing.x / (2. * cfg.grid.zw);
  output[id.x] = vec4f(clamp(next, vec2f(.001), vec2f(.999)), marker.z, length(velocity));

  // Short-lived optical spray above a breaking crest. These ballistic
  // particles do not add mass to the finite-volume grid or feed back into it.
  let dt = cfg.timing.x;
  let index = capacity + id.x;
  var drop = output[index];
  var speed = output[index+capacity].xyz;
  if (drop.w > 0.) {
    speed.y -= cfg.force.y * dt;
    drop = vec4f(drop.xyz + dt * speed, drop.w - dt);
    let uv = (drop.xz/cfg.grid.zw + 1.) * .5;
    let surface = wall(vec2i(uv * (cfg.grid.xy-1.)+.5)).x;
    if (drop.y < surface || any(abs(drop.xz) > cfg.grid.zw)) { drop.w = 0.; }
  } else if (water.w > .34 && water.x > .85) {
    var seed = id.x * 1597334677u + u32(cfg.timing.y)*747796405u;
    seed = (seed ^ (seed >> 16u)) * 2246822519u;
    let chance = f32(seed & 65535u) / 65536.;
    if (chance < dt * 13. * water.w) {
      let xz = (2.*marker.xy-1.) * cfg.grid.zw;
      let kick = vec2f(f32(seed >> 24u), f32((seed >> 16u) & 255u)) / 128. - 1.;
      let launch = (.29+.63*marker.z) * sqrt(cfg.force.y);
      drop = vec4f(xz.x,water.x+.028,xz.y,.74);
      speed = vec3f(velocity.x,launch,velocity.y) + vec3f(kick.x,0,kick.y);
    }
  }
  output[index] = drop;
  output[index+capacity] = vec4f(speed,0);
}
