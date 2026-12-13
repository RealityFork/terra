struct Fixture {
  positionStyle: vec4<f32>,
  colorRange: vec4<f32>,
}

@group(0) @binding(1) var<storage,read> garden: array<u32>;
@group(0) @binding(2) var<storage,read> lamps: array<Fixture>;
@group(0) @binding(3) var evergreen: texture_2d<f32>;
@group(0) @binding(4) var leafSampler: sampler;
@group(0) @binding(6) var moonHorizon: texture_2d<f32>;

const nearClip = .15;
const farClip = 500.0;
const depthScale = farClip/(farClip-nearClip);
const depthOffset = nearClip*depthScale;

fn projectGarden(p: vec3<f32>) -> vec4<f32> {
  let v = p-view.eyeTime.xyz;
  let depth = dot(v,view.forwardFov.xyz);
  let u = dot(v,view.rightAspect.xyz)/(view.forwardFov.w*view.rightAspect.w);
  let y = dot(v,view.upHeight.xyz)/view.forwardFov.w;
  return vec4<f32>(u,y,depth*depthScale-depthOffset,depth);
}

struct Hit {
  distance: f32,
  boundary: f32,
  normal: vec3<f32>,
  kind: u32,
}

fn walled(tile: vec2<i32>) -> bool {
  let side = i32(view.light.x);
  if (any(tile<vec2<i32>(0)) || any(tile>=vec2<i32>(side))) { return true; }
  return ((garden[u32(tile.y)]>>u32(tile.x))&1u)!=0u;
}

fn lightMask(p: vec2<f32>) -> u32 {
  let dim = view.c.w;
  let coordinate = vec2<u32>(clamp((p+view.light.z)*dim/(2.0*view.light.z),
    vec2<f32>(0),vec2<f32>(dim-1.0)));
  return garden[u32(view.light.x)+coordinate.y*u32(dim)+coordinate.x];
}

fn mazeRay(o: vec3<f32>, r: vec3<f32>) -> Hit {
  let unit = view.light.y;
  let mapOrigin = view.light.z;
  let invUnit = 1.0/unit;
  let position = (o.xz+mapOrigin)*invUnit;
  var tile = vec2<i32>(floor(position));
  let step = select(vec2<i32>(-1),vec2<i32>(1),r.xz>=vec2<f32>(0));
  let stride = unit/max(abs(r.xz),vec2<f32>(1e-6));
  var edge = abs(vec2<f32>(tile+max(step,vec2<i32>(0)))-position)*stride;
  let floorDistance = select(80.0,-o.y/min(r.y,-1e-5),r.y<0.0);
  let cap = select(floorDistance,min(floorDistance,(2.7-o.y)/r.y),r.y>.0001);
  var axis = 0u;
  var enter = .0;
  for (var i=0u;i<43u;i++) {
    if (enter>=cap) { break; }
    let leave = min(edge.x,edge.y);
    if (walled(tile)) {
      let p = o+r*enter;
      let contour = noise(p*vec3<f32>(4.2,1.6,4.2));
      let top = 2.12+hash(vec3<f32>(vec2<f32>(tile),5))*.25+(contour-.5)*.36;
      if (p.y<=top) {
        let normal = select(vec3<f32>(0,0,-f32(step.y)),vec3<f32>(-f32(step.x),0,0),axis==0u);
        let inset = (.035+contour*.135)/max(.42,abs(dot(r,normal)));
        return Hit(min(min(leave,floorDistance),enter+inset),enter,normal,1u);
      }
      let overTop = (top-o.y)/min(r.y,-.00001);
      if (r.y<0 && overTop<leave && overTop<floorDistance) {
        return Hit(overTop,overTop,vec3<f32>(0,1,0),1u);
      }
    }
    if (edge.x<edge.y) {
      enter = edge.x; edge.x += stride.x; tile.x += step.x; axis = 0u;
    } else {
      enter = edge.y; edge.y += stride.y; tile.y += step.y; axis = 1u;
    }
  }
  let floorHit = floorDistance<72.0;
  return Hit(select(80.0,floorDistance,floorHit),floorDistance,vec3<f32>(0,1,0),select(0u,2u,floorHit));
}

fn lampColor(lamp: Fixture) -> vec3<f32> {
  let glimmer = .943+.037*sin(view.eyeTime.w*1.8+lamp.positionStyle.x*1.9)+.020*sin(view.eyeTime.w*5.1+lamp.positionStyle.z*.7);
  return lamp.colorRange.rgb * glimmer * view.b.w;
}

fn localLight(p: vec3<f32>, n: vec3<f32>, probe: vec2<f32>, snow: bool) -> vec3<f32> {
  var candidates = lightMask(probe);
  var result = vec3<f32>(0);
  while (candidates != 0u) {
    let id = firstTrailingBit(candidates);
    candidates &= candidates-1u;
    let lamp = lamps[id];
    let delta = lamp.positionStyle.xyz-p;
    let distanceSq = dot(delta,delta);
    let lambert = select(max(.018,dot(n,delta)*inverseSqrt(max(.001,distanceSq))),.65,snow);
    let reach = lamp.colorRange.w*lamp.colorRange.w;
    let fade = 1.0-smoothstep(reach*.28,reach,distanceSq);
    result += lampColor(lamp)*(lambert*fade/max(.165,distanceSq));
  }
  return result;
}

// The eight corners serve both the value and its local slope.
fn foliageField(p: vec3<f32>) -> vec4<f32> {
  let a = floor(p);
  let f = fract(p);
  let u = f*f*(3.0-2.0*f);
  let du = 6.0*f*(1.0-f);
  let b = vec4<f32>(hash(a),hash(a+vec3<f32>(1,0,0)),hash(a+vec3<f32>(0,1,0)),hash(a+vec3<f32>(1,1,0)));
  let c = vec4<f32>(hash(a+vec3<f32>(0,0,1)),hash(a+vec3<f32>(1,0,1)),hash(a+vec3<f32>(0,1,1)),hash(a+vec3<f32>(1,1,1)));
  let x = mix(b.xz,b.yw,u.x);
  let y = mix(c.xz,c.yw,u.x);
  let lo = mix(x.x,x.y,u.y);
  let hi = mix(y.x,y.y,u.y);
  let dx = mix(mix(b.y-b.x,b.w-b.z,u.y),mix(c.y-c.x,c.w-c.z,u.y),u.z)*du.x;
  let dy = mix(x.y-x.x,y.y-y.x,u.z)*du.y;
  return vec4<f32>(dx,dy,(hi-lo)*du.z,mix(lo,hi,u.z));
}

struct Hedge {
  albedo: vec3<f32>,
  n: vec3<f32>,
}

fn hedge(p: vec3<f32>, face: vec3<f32>, depth: f32) -> Hedge {
  let pattern = foliageField(p*vec3<f32>(4.4,3.1,4.4));
  let slope = pattern.xyz-face*dot(face,pattern.xyz);
  let top = face.y>.5;
  let across = abs(face.x)>.5;
  let u = select(select(p.xy,p.zy,across),p.xz,top);
  let uv = u*.84+vec2<f32>(pattern.w,-pattern.w)*.13;
  let level = log2(max(1.0,depth*.79));
  let material = textureSampleLevel(evergreen,leafSampler,uv,level);
  let crest = smoothstep(1.62,2.22,p.y)*(.22+.47*pattern.w)+select(0.0,.46,top);
  let snow = smoothstep(.09,.68,material.a+crest);
  var snowSlope = vec3<f32>(0);
  if (snow>.08 && depth<13.0) {
    let acrossSlope = textureSampleLevel(evergreen,leafSampler,uv+vec2<f32>(.009,0),level).a-material.a;
    let upSlope = textureSampleLevel(evergreen,leafSampler,uv+vec2<f32>(0,.009),level).a-material.a;
    let tangent = select(vec3<f32>(1,0,0),vec3<f32>(0,0,1),across);
    let bitangent = select(vec3<f32>(0,1,0),vec3<f32>(0,0,1),top);
    snowSlope = -(tangent*acrossSlope+bitangent*upSlope)*1.95;
  }
  let n = normalize(face+slope*mix(.35,.16,snow)+snowSlope*snow);
  let flakes = vec3<f32>(.64,.75,.88)*(.79+.19*pattern.w);
  let albedo = mix(material.rgb*(.64+.46*pattern.w),flakes,snow);
  return Hedge(albedo,n);
}

fn groundSnow(p: vec3<f32>, depth: f32) -> vec3<f32> {
  let lumps = noise(vec3<f32>(p.x*2.8,3.9,p.z*2.8));
  let grain = noise(vec3<f32>(p.x*66.0,7.1,p.z*66.0))*(1.0-smoothstep(5.0,15.0,depth));
  let accumulation = smoothstep(.055,.37,p.y);
  let surface = mix(vec3<f32>(.51,.65,.80),vec3<f32>(.67,.77,.91),accumulation);
  return surface*(.79+.19*lumps+.073*grain);
}

fn gardenFog(distance: f32) -> f32 {
  return 1.0-exp(-distance*(.052+.013*view.light.w));
}

fn moonVisibility(p: vec3<f32>) -> f32 {
  let limit = .5/view.c.w;
  let uv = clamp((p.xz+view.light.z)/(2.0*view.light.z),vec2<f32>(limit),vec2<f32>(1.0-limit));
  let horizons = textureSampleLevel(moonHorizon,leafSampler,uv,0);
  let shadowHeight = horizons[u32(view.a.w)]*moonHeightRange;
  return smoothstep(-.14,.10,p.y-shadowHeight);
}

fn gardenShading(p: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>, distance: f32) -> vec3<f32> {
  let dawnFill = select(.09,.24,view.a.w==2.0);
  let ambient = view.c.rgb*(dawnFill+.10*max(0.0,n.y));
  let moon = view.c.rgb*(.88*max(0.0,dot(n,view.b.xyz))*moonVisibility(p));
  let light = localLight(p,n,p.xz,false);
  return mix(albedo*(ambient+moon+light),view.a.rgb,gardenFog(distance));
}

struct ScenePixel {
  @location(0) color: vec4<f32>,
  @builtin(frag_depth) depth: f32,
}

@fragment fn sceneColor(@builtin(position) pixel: vec4<f32>) -> ScenePixel {
  let o = view.eyeTime.xyz;
  let d = rayDirection(pixel.xy);
  let hit = mazeRay(o,d);
  let fog = view.a.rgb;
  let moon = max(dot(d,view.b.xyz),0.0);
  let sky = mix(fog,fog*.24,smoothstep(.0,.78,d.y));
  let halo = view.c.rgb*(.20*pow(moon,150.0)+.15*pow(moon,24.0));
  let disk = smoothstep(.99958,.99979,moon)*select(5.3,1.15,view.a.w==2.0);
  var color = sky+halo+view.c.rgb*disk;
  if (view.a.w==3.0 && d.y>.03) {
    let heading = atan2(d.x,d.z);
    let band = .20+.08*sin(heading*3.7+view.eyeTime.w*.08)+.04*sin(heading*13.0);
    let curtain = exp(-abs(d.y-band)*16.0);
    let folds = .25+.75*noise(vec3<f32>(heading*7.4,view.eyeTime.w*.05,3.1));
    color += vec3<f32>(.09,.68,.44)*curtain*folds+vec3<f32>(.22,.08,.37)*pow(curtain,.46)*.44;
  }
  var depth = 1.0;
  if (hit.kind==1u) {
    let p = o+d*hit.distance;
    let edge = o+d*hit.boundary;
    let surface = hedge(edge,hit.normal,hit.distance);
    let albedo = surface.albedo*mix(.58,1.0,smoothstep(.0,1.6,p.y));
    color = gardenShading(edge+hit.normal*.085,surface.n,albedo,hit.distance);
    let forwardDistance = hit.distance*dot(d,view.forwardFov.xyz);
    depth = clamp(depthScale-depthOffset/max(nearClip,forwardDistance),0.0,1.0);
  } else if (hit.kind==2u) {
    // The snow mesh owns floor depth, including tracks below the old plane.
    color = fog;
  }
  return ScenePixel(vec4<f32>(color,1),depth);
}
