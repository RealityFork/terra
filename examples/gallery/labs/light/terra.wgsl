struct Scene {
  clip: mat4x4<f32>,
  eye: vec4<f32>,
  right: vec4<f32>,
  up: vec4<f32>,
  forward: vec4<f32>,
  orb: vec4<f32>,
  projectionDepth: vec4<f32>,
  viewport: vec4<f32>,
  timing: vec4<f32>,
  spotlight: vec4<f32>,
  spotAxis: vec4<f32>,
  studio: vec4<f32>,
}
struct Particle {
  positionHeat: vec4<f32>,
  rotation: vec4<f32>,
  properties: vec4<f32>,
}
@group(0) @binding(0) var<uniform> scene: Scene;
@group(1) @binding(0) var<storage, read> particles: array<Particle>;
@group(1) @binding(3) var hdr: texture_2d<f32>;
@group(1) @binding(4) var bloom: texture_2d<f32>;
@group(1) @binding(5) var sceneDepth: texture_depth_2d;
@group(1) @binding(6) var screenSampler: sampler;

fn norm(v: vec3<f32>) -> vec3<f32> { return v * inverseSqrt(max(dot(v, v), 0.00000001)); }
fn hash(v: f32) -> f32 { return fract(sin(v * 91.153 + 17.2) * 4375.13); }
fn rotate(v: vec3<f32>, q: vec4<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}
fn orbLight(p: vec3<f32>) -> vec3<f32> {
  let d = p - scene.orb.xyz;
  return vec3<f32>(1.0, 0.79, 0.59) * scene.orb.w * 3.1 / (0.12 + dot(d,d));
}
fn spotLight(p: vec3<f32>) -> vec3<f32> {
  let d = p - scene.spotlight.xyz;
  return vec3<f32>(1.0, 0.82, 0.63) * scene.spotlight.w *
    smoothstep(scene.spotAxis.w, 0.999, dot(norm(d), scene.spotAxis.xyz)) / max(0.5, dot(d,d));
}

struct Screen { @builtin(position) position: vec4<f32>, @location(0) ndc: vec2<f32> }
@vertex fn full(@builtin(vertex_index) index: u32) -> Screen {
  let p = array<vec2<f32>,3>(vec2<f32>(-1,-1),vec2<f32>(3,-1),vec2<f32>(-1,3))[index];
  return Screen(vec4<f32>(p,0,1), p);
}
struct Backdrop { @location(0) color: vec4<f32>, @builtin(frag_depth) depth: f32 }
@fragment fn backdrop(input: Screen) -> Backdrop {
  let origin = scene.eye.xyz;
  let ray = norm(scene.forward.xyz + scene.right.xyz * input.ndc.x + scene.up.xyz * input.ndc.y);
  let floorY = scene.studio.x;
  let wallZ = scene.studio.y;
  let r = scene.studio.z;
  var distance = 60.0;
  var n = vec3<f32>(0,0,1);
  let wall = (wallZ - origin.z) / min(ray.z, -0.00001);
  if (wall > 0.0 && (origin + wall * ray).y >= floorY + r) { distance = wall; }
  if (ray.y < -0.00001) {
    let floor = (floorY - origin.y) / ray.y;
    if (floor > 0.0 && floor < distance && (origin + floor * ray).z >= wallZ + r) {
      distance = floor;
      n = vec3<f32>(0,1,0);
    }
  }
  let center = vec2<f32>(floorY+r, wallZ+r);
  let o = origin.yz - center;
  let a = dot(ray.yz,ray.yz);
  let b = dot(ray.yz,o);
  let disc = b*b - a*(dot(o,o)-r*r);
  if (a > 0.00001 && disc >= 0.0) {
    let cove = (-b + sqrt(disc))/a;
    let p = origin.yz + ray.yz*cove;
    if (cove > 0.0 && cove < distance && all(p <= center)) {
      distance = cove;
      n = vec3<f32>(0.0, normalize(center-p));
    }
  }
  let p = origin + distance * ray;
  var color = vec3<f32>(0.009, 0.010, 0.013);
  if (distance < 60.0) {
    let diffuse = max(0.0, dot(n, norm(scene.orb.xyz-p)));
    let spot = max(0.0, dot(n, norm(scene.spotlight.xyz-p)));
    let grain = 0.91 + 0.09 * hash(floor(input.position.x) + floor(input.position.y)*417.0);
    color += grain * vec3<f32>(0.30, 0.28, 0.26) * (0.03 + diffuse*orbLight(p) + spot*spotLight(p)*0.4);
  }
  let centerDelta = origin - scene.orb.xyz;
  let projected = -dot(centerDelta,ray);
  let perpendicular2 = max(0.0, dot(centerDelta,centerDelta) - projected*projected);
  let orbRadius = scene.studio.w;
  if (projected > 0.0 && perpendicular2 < orbRadius*orbRadius) {
    distance = min(distance, projected - sqrt(orbRadius*orbRadius - perpendicular2));
    color = vec3<f32>(1.0,0.85,0.66) * scene.orb.w * 14.0;
  }
  // Closed-form warm haze around the point light and sparse sampling along the studio spotlight.
  let blur = sqrt(perpendicular2 + 0.035);
  let haze = (atan((distance-projected)/blur) + atan(projected/blur)) / blur;
  color += max(haze, 0.0)*vec3<f32>(1.0,0.85,0.68)*0.017*scene.orb.w;
  var shaft = vec3<f32>(0);
  for (var i=0u; i<12u; i++) {
    let sampleDistance = (f32(i) + 0.5) * min(distance, 28.0)/12.0;
    shaft += spotLight(origin+ray*sampleDistance);
  }
  color += shaft*0.012;
  let clip = scene.clip * vec4<f32>(origin + distance * ray, 1.0);
  return Backdrop(vec4<f32>(color,1.0), clamp(clip.z/clip.w,0.0,1.0));
}

struct CubeVarying {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) local: vec3<f32>,
  @location(3) @interpolate(flat) props: vec2<f32>,
}
@vertex fn cube(@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>,
    @builtin(instance_index) index: u32) -> CubeVarying {
  let part = particles[index];
  let start = part.properties.z * 0.7;
  let appear = smoothstep(start, start + 0.3, scene.timing.z);
  let world = part.positionHeat.xyz + rotate(position,part.rotation)*part.properties.x*appear;
  return CubeVarying(scene.clip*vec4<f32>(world,1),world,rotate(normal,part.rotation),position,
    vec2<f32>(part.properties.z,part.positionHeat.w));
}
@fragment fn cubeColor(input: CubeVarying) -> @location(0) vec4<f32> {
  let seed = input.props.x;
  let n = norm(input.normal);
  let view = norm(scene.eye.xyz - input.world);
  let light = norm(scene.orb.xyz - input.world);
  let reflectivity = step(0.76,seed) + (1.0-step(0.50,seed));
  let palette = mix(vec3<f32>(0.075,0.067,0.064),vec3<f32>(0.76,0.69,0.56),smoothstep(0.48,0.75,seed));
  let spectral = 0.52 + 0.48*cos(vec3<f32>(0,2,4) + seed*29.0 + 5.2*dot(n,view));
  let base = mix(palette, 0.4*spectral + 0.12, step(0.85,seed)*0.8);
  let sheen = pow(max(dot(n,norm(view+light)),0.0),mix(18.0,64.0,reflectivity));
  let faceEdge = smoothstep(0.40,0.50,dot(abs(input.local),vec3<f32>(1.0))-0.50);
  let incidence = max(0.0,dot(n,light));
  let spec = orbLight(input.world) * (incidence*0.55*base + sheen*(0.12+reflectivity*0.95) + 0.10*incidence*faceEdge);
  let key = spotLight(input.world)*max(0.0,dot(n,norm(scene.spotlight.xyz-input.world))) * base * 0.65;
  let fill = base * (0.04 + 0.045 * max(n.y,0.0)) + 0.032* spectral*reflectivity*pow(1.0-max(dot(n,view),0.0),3.0);
  let ember = vec3<f32>(1.5,0.32,0.11)*input.props.y*input.props.y;
  return vec4<f32>(spec + key + fill + ember,1.0);
}

struct FlakeVarying {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) @interpolate(flat) color: vec3<f32>,
  @location(2) @interpolate(flat) lens: f32,
}
@vertex fn flake(@builtin(vertex_index) vertex: u32, @builtin(instance_index) index: u32) -> FlakeVarying {
  let corners = array<vec2<f32>,6>(vec2<f32>(-1,-1),vec2<f32>(1,-1),vec2<f32>(-1,1),
    vec2<f32>(-1,1),vec2<f32>(1,-1),vec2<f32>(1,1));
  let part = particles[index];
  let p = part.positionHeat.xyz;
  let center = scene.clip * vec4<f32>(p,1);
  let seed = part.properties.z;
  let right = rotate(vec3<f32>(1.0, 0.0, 0.0), part.rotation);
  let angle = atan2(dot(right,norm(scene.up.xyz)), dot(right,norm(scene.right.xyz)));
  let corner = corners[vertex];
  let axis = vec2<f32>(cos(angle),sin(angle));
  let rotated = vec2<f32>(dot(vec2<f32>(axis.x,-axis.y),corner),dot(axis.yx,corner));
  let depth = max(center.w,0.2);
  let sharpRadius = part.properties.x*scene.viewport.w/depth;
  let lens = smoothstep(0.7,4.0,abs(center.w-scene.viewport.z));
  let radius = min(12.0, max(0.45, sharpRadius + lens*(1.4+3.0*hash(seed*238.0))));
  let diffuse = orbLight(p)*0.36 + spotLight(p)*0.40 + vec3<f32>(0.022,0.025,0.033);
  let normal = rotate(vec3<f32>(0.0,0.0,1.0),part.rotation);
  let facing = 0.048+1.1*pow(abs(dot(normal,norm(scene.eye.xyz-p))),13.0);
  let energy = min(0.95,sharpRadius*sharpRadius/(radius*radius))*facing*scene.timing.z*scene.timing.w;
  return FlakeVarying(center+vec4<f32>(rotated*radius*2.0/scene.viewport.xy*center.w,0,0),corner,
    diffuse*energy*(0.8+seed*0.5)+energy*part.positionHeat.w*vec3<f32>(0.27,0.045,0.02),lens);
}
@fragment fn flakeColor(input: FlakeVarying) -> @location(0) vec4<f32> {
  let r = length(input.uv);
  let bokeh = (1.0-smoothstep(0.79,1.0,r)) * (0.5 + smoothstep(0.50,0.88,r)*0.50);
  let sharp = 1.0-smoothstep(0.70,1.0,max(abs(input.uv.x),abs(input.uv.y)));
  return vec4<f32>(input.color*mix(sharp,bokeh,input.lens),0.0);
}

fn sceneColor(uv: vec2<f32>) -> vec3<f32> {
  return textureSampleLevel(hdr,screenSampler,uv,0).rgb;
}
@fragment fn finish(input: Screen) -> @location(0) vec4<f32> {
  let uv = input.ndc * vec2<f32>(0.5,-0.5) + 0.5;
  let depth = textureLoad(sceneDepth,vec2<i32>(input.position.xy),0);
  let near = scene.projectionDepth.x;
  let far = scene.projectionDepth.y;
  let distance = near*far/max(near,far-depth*(far-near));
  let coc = min(8.0,max(0.0,abs(distance-scene.viewport.z)-0.55)*1.30);
  var rgb = sceneColor(uv);
  if (coc > 0.75) {
    for (var i=0u; i<8u; i++) {
      let a = 2.399963*f32(i);
      let r = sqrt((f32(i)+0.5)/8.0);
      rgb += sceneColor(uv+vec2<f32>(cos(a),sin(a))*r*coc/scene.viewport.xy);
    }
    rgb *= 1.0/9.0;
  }
  let glow = max(textureSampleLevel(bloom,screenSampler,uv,0).rgb-sceneColor(uv),vec3<f32>(0));
  rgb += glow;
  let fringe = input.ndc * (0.65*dot(input.ndc,input.ndc)) / scene.viewport.xy;
  rgb.r += 0.32*(sceneColor(uv+fringe).r-sceneColor(uv).r);
  rgb.b += 0.32*(sceneColor(uv-fringe).b-sceneColor(uv).b);
  rgb = max(rgb,vec3<f32>(0.0));
  let vignette = 1.0 - 0.36*smoothstep(0.25,1.33,length(input.ndc));
  rgb *= vignette;
  rgb = clamp((rgb*(2.51*rgb+0.03))/(rgb*(2.43*rgb+0.59)+0.14),vec3<f32>(0),vec3<f32>(1));
  let grain = (hash(input.position.x + input.position.y * 159.72 + floor(scene.timing.x*30.0)*260.3)-0.5)*0.027;
  return vec4<f32>(clamp(pow(rgb,vec3<f32>(1.0/2.2))+grain,vec3<f32>(0),vec3<f32>(1)),1);
}
