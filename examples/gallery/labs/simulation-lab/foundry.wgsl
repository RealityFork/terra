struct Frame {
  view: mat4x4<f32>,
  projection: mat4x4<f32>,
  core: vec4<f32>,
  stage: vec4<f32>,
}
struct Body {
  position: vec4<f32>,
  motion: vec4<f32>,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var viewDepth: texture_2d<f32>;
@group(0) @binding(3) var normalRoughness: texture_2d<f32>;
@group(0) @binding(4) var occlusion: texture_2d<f32>;
@group(0) @binding(5) var particleIds: texture_2d<u32>;
@group(0) @binding(6) var brdfLut: texture_2d<f32>;
@group(0) @binding(7) var sampleLinear: sampler;

const pi = 3.141592653589793;
const corners = array<vec2<f32>, 6>(
  vec2<f32>(-1,-1), vec2<f32>(1,-1), vec2<f32>(-1,1),
  vec2<f32>(-1,1), vec2<f32>(1,-1), vec2<f32>(1,1),
);

struct Impostor {
  @builtin(position) clip: vec4<f32>,
  @location(0) ray: vec3<f32>,
  @location(1) @interpolate(flat) sphere: vec4<f32>,
  @location(2) @interpolate(flat) id: u32,
}

@vertex fn sphereVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> Impostor {
  let world = bodies[i].position;
  let radius = world.w * frame.stage.z;
  let center = (frame.view * vec4<f32>(world.xyz,1)).xyz;
  // Pad the screen quad for perspective and off-axis spheres.
  let padding = 1.16 + length(center.xy) / max(1.0,-center.z) * 0.29;
  let viewPoint = center + vec3<f32>(corners[vertex] * radius * padding,0);
  return Impostor(frame.projection * vec4<f32>(viewPoint,1), viewPoint, vec4<f32>(center,radius), i);
}

fn materialNormal(n: vec3<f32>) -> vec4<f32> {
  let variation = max(abs(dpdx(n)), abs(dpdy(n)));
  // Filter the specular lobe by the pixel's angular footprint.
  let roughness = min(1.0, 0.1 + max(variation.x, max(variation.y, variation.z)));
  return vec4<f32>(n, roughness);
}

struct GBuffer {
  @location(0) distance: f32,
  @location(1) surface: vec4<f32>,
  @location(2) id: u32,
  @builtin(frag_depth) depth: f32,
}

@fragment fn sphereSurface(in: Impostor) -> GBuffer {
  let ray = normalize(in.ray);
  let h = dot(ray,in.sphere.xyz);
  let chord = h*h - dot(in.sphere.xyz,in.sphere.xyz) + in.sphere.w*in.sphere.w;
  let p = ray * (h - sqrt(max(chord, 0.0)));
  let surface = materialNormal(normalize(p - in.sphere.xyz));
  if (chord <= 0.0 || h <= 0.0) { discard; }
  let clip = frame.projection * vec4<f32>(p,1);
  return GBuffer(-p.z, surface, in.id, clamp(clip.z / clip.w,0,1));
}

struct MeshVertex {
  @builtin(position) clip: vec4<f32>,
  @location(0) viewPosition: vec3<f32>,
  @location(1) viewNormal: vec3<f32>,
  @location(2) @interpolate(flat) id: u32,
}

@vertex fn sphereMesh(@location(0) unitPosition: vec3<f32>, @builtin(instance_index) id: u32) -> MeshVertex {
  let sphere = bodies[id].position;
  let point = sphere.xyz+unitPosition*(sphere.w*frame.stage.z);
  let position = (frame.view*vec4<f32>(point,1)).xyz;
  let normal = (frame.view*vec4<f32>(unitPosition,0)).xyz;
  return MeshVertex(frame.projection*vec4<f32>(position,1),position,normal,id);
}

struct MeshSurface {
  @location(0) distance: f32,
  @location(1) surface: vec4<f32>,
  @location(2) id: u32,
}

@fragment fn meshSurface(in: MeshVertex) -> MeshSurface {
  return MeshSurface(-in.viewPosition.z, materialNormal(normalize(in.viewNormal)), in.id);
}

@fragment fn meteorSurface(in: MeshVertex) -> MeshSurface {
  let normal = normalize(cross(dpdy(in.viewPosition),dpdx(in.viewPosition)));
  return MeshSurface(-in.viewPosition.z, vec4f(normal,0.1), in.id);
}

@vertex fn fullscreen(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
  let quad = array<vec2<f32>, 3>(vec2<f32>(-1,-1),vec2<f32>(3,-1),vec2<f32>(-1,3));
  return vec4<f32>(quad[vertex],0,1);
}

fn toView(pixel: vec2<f32>, extent: vec2<f32>, distance: f32) -> vec3<f32> {
  let xy = (pixel / extent * 2.0 - 1.0) * vec2<f32>(1,-1);
  return vec3<f32>(xy.x * distance / frame.projection[0].x,xy.y * distance / frame.projection[1].y,-distance);
}

fn pixelIndex(pixel: vec2<f32>, extent: vec2<f32>) -> vec2<i32> {
  return vec2<i32>(clamp(pixel, vec2<f32>(0), extent-1.0));
}

fn extendHorizon(pixel: vec2<f32>, extent: vec2<f32>, p: vec3<f32>, eye: vec3<f32>, previous: f32, weight: f32) -> f32 {
  let depth = textureLoad(viewDepth, pixelIndex(pixel, extent), 0).r;
  if (depth <= 0.0 || abs(depth+p.z) >= 2.0) { return previous; }
  let delta = toView(pixel, extent, depth)-p;
  let cosine = dot(eye, delta) * inverseSqrt(max(dot(delta,delta), 1e-12));
  return previous + weight * max(0.0, cosine-previous);
}

// 5 × 5 rotation pattern from the standard Siamese magic square.
const horizonRotations = array<u32,25>(
  9, 3, 22, 16, 15, 2, 21, 20, 14, 8, 25, 19, 13, 7, 1,
  18, 12, 6, 5, 24, 11, 10, 4, 23, 17,
);

// Screen-space horizon integral. The samples cover a 0.25 m radius and
// accept up to 2 m of depth separation, as in the reference scene.
@fragment fn horizonOcclusion(@builtin(position) pixel: vec4<f32>) -> @location(0) f32 {
  let extent = vec2<f32>(textureDimensions(viewDepth));
  let index = vec2<i32>(pixel.xy);
  let depth = textureLoad(viewDepth,index,0).r;
  if (depth <= 0.0) { return 1.0; }
  let p = toView(pixel.xy,extent,depth);
  let n = normalize(textureLoad(normalRoughness,index,0).xyz);
  let eye = normalize(-p);
  let pattern = (u32(extent.y)-1u-u32(index.y))%5u*5u+u32(index.x)%5u;
  let phase = f32(horizonRotations[pattern]) * (2.0*pi/25.0);
  let noiseDirection = normalize(floor((vec2<f32>(cos(phase),sin(phase))*0.5+0.5)*255.0)*(2.0/255.0)-1.0);
  let screenRadius = 0.125*extent.y*frame.projection[1].y/depth;
  var visibility = 0.0;
  for (var slice = 0u; slice < 3u; slice++) {
    let angle = f32(slice)*pi/3.0;
    let worldAxis = vec3<f32>(
      noiseDirection.x*cos(angle)-noiseDirection.y*sin(angle),
      noiseDirection.y*cos(angle)+noiseDirection.x*sin(angle), 0);
    let normalToSlice = normalize(cross(worldAxis,eye));
    let tangent = cross(normalToSlice,eye);
    let projected = normalize(n-normalToSlice*dot(n,normalToSlice));
    let openCosine = dot(eye,cross(projected,normalToSlice));
    var front = openCosine;
    var back = -openCosine;
    for (var step = 0u; step < 6u; step++) {
      let offset = worldAxis.xy * vec2<f32>(1,-1) * (screenRadius*f32(step+1u)/6.0);
      let weight = 2.0/f32(step+2u);
      front = extendHorizon(pixel.xy+offset,extent,p,eye,front,weight);
      back = extendHorizon(pixel.xy-offset,extent,p,eye,back,weight);
    }
    let horizon = clamp(vec2<f32>(front,back), vec2<f32>(-1), vec2<f32>(1));
    let sinHorizon = sqrt(max(vec2<f32>(0),1.0-horizon*horizon));
    let alongTangent = 0.5*(acos(horizon.y)-acos(horizon.x)+sinHorizon.x*horizon.x-sinHorizon.y*horizon.y);
    let alongEye = 0.5*(2.0-dot(horizon,horizon));
    visibility += dot(projected,tangent)*alongTangent + dot(projected,eye)*alongEye;
  }
  return clamp(visibility/3.0,0.0,1.0);
}

fn filteredOcclusion(pixel: vec2<f32>, extent: vec2<f32>, p: vec3<f32>, normal: vec3<f32>) -> f32 {
  let center = textureLoad(occlusion, vec2<i32>(pixel), 0).r;
  let seed = u32(pixel.x)%64u + ((u32(extent.y)-1u-u32(pixel.y))%64u)*64u;
  let angle = particleHash(seed)*0.6+0.2;
  let transform = mat2x2<f32>(sin(angle),-cos(angle),sin(angle),cos(angle));
  var total = center;
  var weight = 1.0;
  for (var tap = 0u; tap < 16u; tap++) {
    let phase = f32(tap)*pi/4.0;
    let radius = 1.0+4.0*f32(tap)/15.0;
    let point = pixel + transform*vec2<f32>(cos(phase),sin(phase))*radius;
    let depth = textureLoad(viewDepth, pixelIndex(point,extent), 0).r;
    if (depth <= 0.0) { continue; }
    let uv = point/extent;
    let otherAo = textureSampleLevel(occlusion, sampleLinear, uv, 0).r;
    let otherNormal = normalize(textureSampleLevel(normalRoughness, sampleLinear, uv, 0).xyz);
    let depthWeight = max(1.0-abs(dot(p-toView(point,extent,depth),normal))*0.2,0.0);
    let lumaWeight = max(1.0-abs(otherAo-center)*0.2,0.0);
    let normalWeight = pow(max(dot(normal,otherNormal),0.0),5.0);
    let factor = depthWeight*lumaWeight*normalWeight;
    total += otherAo*factor;
    weight += factor;
  }
  return total/weight;
}

fn bodyColor(id: u32) -> vec3<f32> {
  if (id == 0u) { return vec3<f32>(0.5); }
  return vec3<f32>(particleHash(id),particleHash(id+2u),particleHash(id+3u))*0.9+0.1;
}

fn directionalAlbedo(noX: f32, roughness: f32) -> vec2<f32> {
  let size = f32(textureDimensions(brdfLut).y);
  return textureSampleLevel(brdfLut, sampleLinear, vec2<f32>(noX,(roughness*(size-1.0)+0.5)/size), 0).rg;
}

fn lighting(n: vec3<f32>, eye: vec3<f32>, pigment: vec3<f32>, roughness: f32, dfgEye: vec2<f32>,
  direction: vec3<f32>, radiance: vec3<f32>) -> vec3<f32> {
  let phase = max(0.0,dot(-eye,normalize(direction+0.1*n)));
  let scattered = pigment * (phase*phase*1.25);
  let facingLight = max(0.0,dot(n,direction));
  if (facingLight <= 0.0) { return radiance*scattered; }

  let h = normalize(direction+eye);
  let facingEye = max(0.0,dot(n,eye));
  let facingHalf = max(0.0,dot(n,h));
  let viewHalf = clamp(dot(eye,h),0.0,1.0);
  let fresnel = mix(pigment,vec3<f32>(1.0),exp2((-5.55473*viewHalf-6.98316)*viewHalf));
  let alpha = roughness*roughness;
  let alphaSquared = alpha*alpha;
  let peak = 1.0+(alphaSquared-1.0)*facingHalf*facingHalf;
  let distribution = alphaSquared/(pi*peak*peak);
  let visibility = 0.5/max(1e-6,
    facingEye*sqrt(alphaSquared+(1.0-alphaSquared)*facingLight*facingLight)+
    facingLight*sqrt(alphaSquared+(1.0-alphaSquared)*facingEye*facingEye));

  let dfgLight = directionalAlbedo(facingLight, roughness);
  let averageFresnel = mix(pigment,vec3<f32>(1.0),1.0/21.0);
  let missingEnergy = (1.0-dfgEye.x-dfgEye.y)*(1.0-dfgLight.x-dfgLight.y);
  let reflectEye = pigment*dfgEye.x+dfgEye.y;
  let reflectLight = pigment*dfgLight.x+dfgLight.y;
  let bounce = reflectEye*reflectLight*averageFresnel*missingEnergy/
    (1.0-missingEnergy*averageFresnel*averageFresnel+1e-6);
  return radiance*(scattered+facingLight*(fresnel*distribution*visibility+bounce));
}

fn acesResponse(color: vec3<f32>) -> vec3<f32> {
  let exposed = color/0.6;
  let working = vec3<f32>(
    dot(exposed,vec3<f32>(0.59719,0.35458,0.04823)),
    dot(exposed,vec3<f32>(0.07600,0.90834,0.01566)),
    dot(exposed,vec3<f32>(0.02840,0.13383,0.83777)),
  );
  let compressed = (working*(working+0.0245786)-0.000090537)/(working*(working+0.4329510)*0.983729+0.238081);
  return clamp(vec3<f32>(
    dot(compressed,vec3<f32>(1.60475,-0.53108,-0.07367)),
    dot(compressed,vec3<f32>(-0.10208,1.10813,-0.00605)),
    dot(compressed,vec3<f32>(-0.00327,-0.07276,1.07602)),
  ),vec3<f32>(0.0),vec3<f32>(0.999));
}

fn hdrForDisplayLinear(color: vec3<f32>) -> vec4<f32> {
  // Terra's SDR presentation applies Reinhard before the sRGB transfer.
  return vec4<f32>(color/(1.0-color),1.0);
}

override basaltSurface: bool = false;

@fragment fn material(@builtin(position) fragment: vec4<f32>) -> @location(0) vec4<f32> {
  let extent = vec2<f32>(textureDimensions(viewDepth));
  let samplePoint = fragment.xy*extent/frame.stage.xy;
  let pixel = pixelIndex(samplePoint,extent);
  let depth = textureLoad(viewDepth,pixel,0).r;
  if (depth <= 0.0) {
    let radius = length(samplePoint - 0.5*extent) / length(0.5*extent);
    let gray = 1.0-0.25*radius;
    let display = min(0.999, pow((gray+0.055)/1.055, 2.4));
    return hdrForDisplayLinear(vec3<f32>(display));
  }

  let center = vec2<f32>(pixel)+0.5;
  let surface = textureLoad(normalRoughness,pixel,0);
  let p = toView(center,extent,depth);
  let n = normalize(surface.xyz);
  let eye = normalize(-p);
  if (basaltSurface) {
    let viewRotation = mat3x3f(frame.view[0].xyz,frame.view[1].xyz,frame.view[2].xyz);
    let stoneNormal = transpose(viewRotation)*n;
    let key = max(0.0,dot(stoneNormal,normalize(vec3f(-0.65,0.8,0.55))));
    let fill = max(0.0,dot(stoneNormal,normalize(vec3f(0.75,0.15,-0.6))));
    let mineral = 0.5+0.5*sin(dot(stoneNormal,vec3f(3.1,-5.7,7.3)));
    let basalt = mix(vec3f(0.065,0.054,0.049),vec3f(0.18,0.15,0.127),mineral);
    let ambient = filteredOcclusion(center,extent,p,n);
    let color = basalt*(0.24+2.6*key+0.64*fill)*ambient;
    return hdrForDisplayLinear(acesResponse(color));
  }
  let pigment = bodyColor(textureLoad(particleIds,pixel,0).r);
  let roughness = surface.w;
  let dfgEye = directionalAlbedo(max(0.0,dot(n,eye)),roughness);
  let redDirection = normalize((frame.view*vec4<f32>(-1,-1,-2,0)).xyz);
  let blueDirection = normalize((frame.view*vec4<f32>(1,1,-2,0)).xyz);
  let core = (frame.view*vec4<f32>(frame.core.xyz,1)).xyz-p;
  let distanceSquared = dot(core,core);
  let white = lighting(n,eye,pigment,roughness,dfgEye,normalize(core),vec3<f32>(2.0/max(0.01,distanceSquared)));
  let red = lighting(n,eye,pigment,roughness,dfgEye,redDirection,vec3<f32>(2.0,0.2339413,0.05911367));
  let blue = lighting(n,eye,pigment,roughness,dfgEye,blueDirection,vec3<f32>(0.05911367,0.2339413,2.0));
  let visibility = filteredOcclusion(center,extent,p,n);
  return hdrForDisplayLinear(acesResponse(visibility*(white+red+blue)));
}
