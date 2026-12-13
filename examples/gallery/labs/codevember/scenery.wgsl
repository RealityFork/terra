struct Scenery {
  eyeTime: vec4<f32>,
  forwardFov: vec4<f32>,
  rightAspect: vec4<f32>,
  upHeight: vec4<f32>,
  light: vec4<f32>,
  a: vec4<f32>,
  b: vec4<f32>,
  c: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view: Scenery;

@vertex fn sceneryVertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  let triangle = array<vec2<f32>,3>(vec2<f32>(-1,-1),vec2<f32>(3,-1),vec2<f32>(-1,3));
  return vec4<f32>(triangle[index],0,1);
}

fn screen(pixel: vec2<f32>) -> vec2<f32> {
  let h = view.upHeight.w;
  return vec2<f32>(2.0*pixel.x/h-view.rightAspect.w,1.0-2.0*pixel.y/h);
}

fn rayDirection(pixel: vec2<f32>) -> vec3<f32> {
  let p = screen(pixel)*view.forwardFov.w;
  return normalize(view.forwardFov.xyz+view.rightAspect.xyz*p.x+view.upHeight.xyz*p.y);
}

fn hash(p: vec3<f32>) -> f32 {
  let q = fract(p*0.1031);
  let n = q+dot(q,q.yzx+33.33);
  return fract((n.x+n.y)*n.z);
}

fn noise(p: vec3<f32>) -> f32 {
  let a = floor(p);
  let f = fract(p);
  let u = f*f*(3.0-2.0*f);
  let x = vec3<f32>(1,0,0);
  let y = vec3<f32>(0,1,0);
  let z = vec3<f32>(0,0,1);
  return mix(
    mix(mix(hash(a),hash(a+x),u.x),mix(hash(a+y),hash(a+x+y),u.x),u.y),
    mix(mix(hash(a+z),hash(a+x+z),u.x),mix(hash(a+y+z),hash(a+x+y+z),u.x),u.y),u.z);
}

fn smoothNoise(p: vec3<f32>) -> f32 {
  return 0.58*noise(p)+0.27*noise(p*2.07+2.34)+0.15*noise(p*4.11+7.64);
}

fn sphereHit(o: vec3<f32>, d: vec3<f32>, radius: f32) -> vec2<f32> {
  let b = dot(o,d);
  let discriminant = b*b-dot(o,o)+radius*radius;
  if (discriminant < 0.0) { return vec2<f32>(-1.0); }
  let delta = sqrt(discriminant);
  return vec2<f32>(-b-delta,-b+delta);
}
