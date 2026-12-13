struct Footprint {
  // Position, walking axis and snow-cover time at contact.
  step: vec4<f32>,
  contact: vec4<f32>,
}

struct FootprintTiles {
  cover: vec4<f32>,
  marks: array<Footprint>,
}

@group(0) @binding(5) var<storage,read> tracks: FootprintTiles;
const footprintsPerCell = 8u;
const footprintDepthMeters = .10;
const footprintShoulderMeters = .032;

struct Sole {
  gradient: vec2<f32>,
  distance: f32,
}

fn soleLobe(p: vec2<f32>, center: vec2<f32>, halfSize: vec2<f32>) -> Sole {
  let v = (p-center)/halfSize;
  let d = length(v);
  let scale = min(halfSize.x,halfSize.y);
  return Sole(v*scale/(max(d,.001)*halfSize), (d-1.0)*scale);
}

fn sole(p: vec2<f32>, foot: f32) -> Sole {
  var shape = soleLobe(p,vec2<f32>(.011*foot,.051),vec2<f32>(.059,.092));
  let heel = soleLobe(p,vec2<f32>(-.006*foot,-.087),vec2<f32>(.047,.055));
  let arch = soleLobe(p,vec2<f32>(-.009*foot,-.021),vec2<f32>(.042,.065));
  if (heel.distance<shape.distance) { shape = heel; }
  if (arch.distance<shape.distance) { shape = arch; }
  return shape;
}

struct Imprints {
  depth: f32,
  pressed: f32,
  rim: f32,
  slope: vec2<f32>,
}

fn snowTracks(p: vec2<f32>, lod: f32, treadDetail: f32, shade: bool) -> Imprints {
  var imprints = Imprints(0.0,0.0,0.0,vec2<f32>(0));
  let dimension = i32(view.light.x);
  let tile = vec2<i32>(floor((p+view.light.z)/view.light.y));
  if (lod==0.0 || tracks.cover.x==0.0 || any(tile<vec2<i32>(0)) || any(tile>=vec2<i32>(dimension))) { return imprints; }
  let start = u32(tile.y*dimension+tile.x)*footprintsPerCell;
  for (var i=0u;i<footprintsPerCell;i++) {
    let mark = tracks.marks[start+i];
    if (mark.contact.x==0.0) { break; }
    let delta = p-mark.step.xy;
    if (dot(delta,delta)>.037) { continue; }
    let buried = smoothstep(2.7,14.0,tracks.cover.x-mark.contact.x);
    let opacity = (1.0-buried)*lod;
    if (opacity<.008) { continue; }
    let along = mark.step.zw;
    let across = vec2<f32>(along.y,-along.x);
    let local = vec2<f32>(dot(delta,across),dot(delta,along));
    let shape = sole(local,mark.contact.y);
    if (shape.distance>.016) { continue; }
    let shoulder = clamp(1.0+shape.distance/footprintShoulderMeters,0.0,1.0);
    let compacted = 1.0-shoulder*shoulder*(3.0-2.0*shoulder);
    let depth = footprintDepthMeters*compacted*opacity;
    if (depth>imprints.depth) {
      imprints.depth = depth;
      if (shade) {
        let slope = footprintDepthMeters*opacity*6.0*shoulder*(1.0-shoulder)/footprintShoulderMeters;
        let grooves = 1.0-smoothstep(.10,.22,abs(fract((local.y+abs(local.x)*.42)*42.0)-.5));
        let tread = mix(.91,1.0,grooves*treadDetail*(1.0-smoothstep(.16,.85,slope)));
        imprints.pressed = compacted*tread*opacity;
        imprints.slope = (across*shape.gradient.x+along*shape.gradient.y)*slope;
      }
    }
    if (shade) {
      let rim = max(0.0,1.0-abs(shape.distance-.004)*118.0)*opacity;
      imprints.rim = max(imprints.rim,rim);
    }
  }
  return imprints;
}

struct DriftVertex {
  @builtin(position) clip: vec4<f32>,
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
}

@vertex fn driftVertex(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>) -> DriftVertex {
  return DriftVertex(projectGarden(p),p,n);
}

@fragment fn driftColor(in: DriftVertex) -> ScenePixel {
  let eyeOffset = in.position-view.eyeTime.xyz;
  let distance = length(eyeOffset);
  let direction = eyeOffset/max(distance,.001);
  let baseNormal = normalize(in.normal);
  let lod = 1.0-smoothstep(12.0,24.5,distance);
  let treadDetail = 1.0-smoothstep(4.0,9.0,distance);
  let initial = snowTracks(in.position.xz,lod,treadDetail,true);
  let verticalRate = -dot(baseNormal,direction)/max(baseNormal.y,.16);
  var p = in.position;
  var mark = initial;
  var rasterDepth = in.clip.z;
  if (initial.depth>.0002 && verticalRate>.003) {
    // Intersect the recessed snow surface along the camera ray. The snow
    // mesh tangent supplies the undisturbed height, even on a bank.
    let range = min(.52,footprintDepthMeters*lod/verticalRate);
    let increment = range/10.0;
    var low = 0.0;
    var high = range;
    for (var i=1u;i<=10u;i++) {
      let sampleDistance = f32(i)*increment;
      let samplePoint = in.position+direction*sampleDistance;
      let relief = snowTracks(samplePoint.xz,lod,0.0,false).depth;
      if (sampleDistance*verticalRate>=relief) {
        high = sampleDistance;
        break;
      }
      low = sampleDistance;
    }
    for (var i=0u;i<7u;i++) {
      let mid = (low+high)*.5;
      let samplePoint = in.position+direction*mid;
      let relief = snowTracks(samplePoint.xz,lod,0.0,false).depth;
      if (mid*verticalRate<relief) { low = mid; } else { high = mid; }
    }
    p = in.position+direction*(.5*(low+high));
    mark = snowTracks(p.xz,lod,treadDetail,true);
    let clip = projectGarden(p);
    rasterDepth = clamp(clip.z/clip.w,0.0,1.0);
  }
  let n = normalize(baseNormal-vec3<f32>(mark.slope.x,0,mark.slope.y)*baseNormal.y);
  let freshSnow = groundSnow(in.position,distance);
  let packedSnow = freshSnow*vec3<f32>(.57,.65,.76);
  let shade = mix(1.0,.57,smoothstep(.006,footprintDepthMeters,mark.depth));
  let surface = (mix(freshSnow,packedSnow,mark.pressed)+freshSnow*mark.rim*.11)*shade;
  let color = gardenShading(p+baseNormal*.02,n,surface,length(p-view.eyeTime.xyz));
  return ScenePixel(vec4<f32>(color,1.0),rasterDepth);
}

struct LanternVertex {
  @builtin(position) clip: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) local: vec3<f32>,
  @location(2) @interpolate(flat) lamp: u32,
  @location(3) @interpolate(flat) partId: u32,
  @location(4) fog: f32,
}

@vertex fn lanternVertex(@location(0) vertex: vec3<f32>, @location(1) normal: vec3<f32>,
  @builtin(instance_index) instance: u32) -> LanternVertex {
  let id = instance/9u;
  let partId = instance%9u;
  let lamp = lamps[id];
  let height = lamp.positionStyle.y;
  let style = lamp.positionStyle.w;
  let width = select(.178,.136,style==1.0);
  let offsets = array<vec3<f32>,9>(
    vec3<f32>(0,-height*.52,0),vec3<f32>(0,0,0),vec3<f32>(0,.116,0),vec3<f32>(0,-.109,0),
    vec3<f32>(-.49*width,0,-.49*width),vec3<f32>(-.49*width,0,.49*width),
    vec3<f32>(.49*width,0,-.49*width),vec3<f32>(.49*width,0,.49*width),vec3<f32>(0,-height+.028,0)
  );
  let sizes = array<vec3<f32>,9>(
    vec3<f32>(.041,height-.06,.041),vec3<f32>(width,.208,width),vec3<f32>(width+.053,.044,width+.053),
    vec3<f32>(width+.024,.031,width+.024),vec3<f32>(.017,.235,.017),vec3<f32>(.017,.235,.017),
    vec3<f32>(.017,.235,.017),vec3<f32>(.017,.235,.017),vec3<f32>(.13,.058,.13)
  );
  let p = lamp.positionStyle.xyz+offsets[partId]+vertex*sizes[partId];
  let fog = gardenFog(length(p-view.eyeTime.xyz));
  return LanternVertex(projectGarden(p),normal,vertex,id,partId,fog);
}

@fragment fn lanternColor(in: LanternVertex) -> @location(0) vec4<f32> {
  let glow = lampColor(lamps[in.lamp]);
  let reflection = max(0.0,dot(in.normal,view.b.xyz));
  let metal = view.c.rgb*(.022+.069*reflection)+glow*.016;
  var color = metal;
  if (in.partId == 1u) {
    let vertical = max(0.0,1.0-abs(in.local.y)*1.57);
    let face = max(abs(in.local.x*in.normal.z),abs(in.local.z*in.normal.x));
    let opal = vec3<f32>(.11,.14,.19);
    color = opal+glow*(.51+vertical*.55)*(.77+.23*(1.0-face));
  }
  return vec4<f32>(mix(color,view.a.rgb,in.fog),1.0);
}

const snowQuad = array<vec2<f32>,6>(
  vec2<f32>(-1,-1),vec2<f32>(1,-1),vec2<f32>(-1,1),
  vec2<f32>(-1,1),vec2<f32>(1,-1),vec2<f32>(1,1)
);

struct SnowVertex {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) @interpolate(flat) color: vec3<f32>,
  @location(2) @interpolate(flat) detail: f32,
  @location(3) @interpolate(flat) opacity: f32,
}

@vertex fn snowVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) flake: u32) -> SnowVertex {
  let id = f32(flake);
  let rnd = vec4<f32>(
    hash(vec3<f32>(id,6.13,7.8)),hash(vec3<f32>(id,20.1,4.5)),
    hash(vec3<f32>(id,18.2,3.3)),hash(vec3<f32>(id,11.0,3.9)));
  let time = view.eyeTime.w;
  let drift = (rnd.w-.5)*.36;
  let phase = rnd.z*6.283185;
  let local = flake%3u!=0u;
  let span = select(view.light.z*2.0,16.0,local);
  let origin = select(vec2<f32>(0),view.eyeTime.xz,local);
  let y = fract(rnd.y-time*(.054+.079*rnd.w))*5.7-.08;
  let gust = sin(time*.54+phase)*.28;
  let ripple = cos(time*.81+phase)*.19;
  let wind = vec2<f32>(time*(.20+drift)+gust,time*.125+ripple);
  // Wrap in world space. The local field fades at the wrap radius.
  let xz = origin+(fract(rnd.xz+(wind-origin)/span)-.5)*span;
  let p = vec3<f32>(xz.x,y,xz.y);
  let offset = p-view.eyeTime.xyz;
  let depth = dot(offset,view.forwardFov.xyz);
  let distanceSq = dot(offset,offset);
  let maxDistance = select(338.0,58.0,local);
  if (depth < .24 || distanceSq>maxDistance || y<.025 ||
      abs(dot(offset,view.rightAspect.xyz))>depth*view.forwardFov.w*view.rightAspect.w+.15 ||
      abs(dot(offset,view.upHeight.xyz))>depth*view.forwardFov.w+.15) {
    return SnowVertex(vec4<f32>(2,2,1,1),vec2<f32>(0),vec3<f32>(0),0.0,0.0);
  }
  let pixelSize = view.forwardFov.w*depth/view.upHeight.w;
  let radius = min(.0038+rnd.w*rnd.w*select(.013,.025,local),pixelSize*13.0);
  let extent = max(radius,pixelSize*1.18);
  let corner = snowQuad[vertex];
  let point = p+(view.rightAspect.xyz*corner.x+view.upHeight.xyz*corner.y)*extent;
  let spin = phase+time*(.43+1.0*rnd.y);
  let rotate = mat2x2<f32>(cos(spin),sin(spin),-sin(spin),cos(spin));
  let tint = view.c.rgb*.57+vec3<f32>(.034,.048,.075)+localLight(p,vec3<f32>(0,1,0),p.xz,true)*.40;
  let fog = gardenFog(depth);
  let flakeColor = mix(tint,view.a.rgb*1.39,fog);
  let pixels = radius*view.upHeight.w/(view.forwardFov.w*depth);
  let opacity = smoothstep(.26,.67,depth)*smoothstep(.02,.18,y)
    *(1.0-smoothstep(maxDistance*.58,maxDistance,distanceSq))*(.63+.34*rnd.z)
    * min(1.0,radius/extent);
  return SnowVertex(projectGarden(point),rotate*corner,flakeColor,smoothstep(4.2,10.0,pixels),opacity);
}

fn snowBranch(p: vec2<f32>, start: vec2<f32>, end: vec2<f32>) -> f32 {
  let delta = end-start;
  let t = clamp(dot(p-start,delta)/dot(delta,delta),0.0,1.0);
  return length(p-start-delta*t);
}

@fragment fn snowColor(in: SnowVertex) -> @location(0) vec4<f32> {
  let radial = length(in.uv);
  let antialias = max(.032,fwidth(radial));
  let dotShape = (1.0-smoothstep(.49,.65+antialias,radial))*(.78+.22*(1.0-radial));
  var opacity = dotShape;
  if (in.detail > 0.0) {
    let angle = atan2(in.uv.y,in.uv.x);
    let slice = floor(angle*0.95492965+.5)*(1.04719755);
    let axis = vec2<f32>(cos(slice),sin(slice));
    let local = vec2<f32>(dot(in.uv,axis),abs(dot(in.uv,vec2<f32>(-axis.y,axis.x))));
    let spine = snowBranch(local,vec2<f32>(0,.0),vec2<f32>(.83,0));
    let outer = snowBranch(local,vec2<f32>(.49,0),vec2<f32>(.70,.23));
    let inner = snowBranch(local,vec2<f32>(.29,0),vec2<f32>(.46,.18));
    let crystal = 1.0-smoothstep(.030,.060+antialias*.66,min(spine,min(outer,inner)));
    opacity = mix(dotShape,crystal,in.detail);
  }
  let alpha = opacity*in.opacity;
  return vec4<f32>(in.color*alpha,alpha);
}
