// The opposite rails, base pairs and tracer trails share one moving frame.
// Use the continuous coordinate along the helix for the sound field, even
// when sampling across a rung instead of along a rail.
struct MorphPoint {
  xyz: vec3f,
  tint: vec3f,
  lift: vec2f,
  gain: f32,
}
fn dnaAxis(strand: u32, u: f32) -> f32 {
  let slot = 4u*(strand/16u)+strand%4u;
  return select(u,(f32(slot)+.5)/48.,strand%16u >= 12u);
}
fn helixRoll(t: f32) -> f32 {
  return .32+.21*sin(.18*t)+.13*cos(.26*t);
}
fn helixPoint(u: f32, radius: f32, offset: f32, t: f32) -> vec3f {
  let x = u*2.-1.;
  let phi = 7.8*x-.66*t+.47*sin(3.2*x+.21*t)+offset;
  let swell = .38*sin(4.*x+.28*t)+.19*sin(7.*x-.18*t);
  let rail = vec3f(x*5.82,swell+radius*cos(phi),.46*cos(4.5*x-.22*t)+radius*sin(phi));
  return vec3f(turn(rail.xy,helixRoll(t)),rail.z);
}
fn helix(strand: u32, along: f32, angle: f32, h: f32, j: f32, level: f32) -> MorphPoint {
  let t = scene.viewport.w;
  let rung = strand%16u >= 12u;
  let side = select(-1.,1.,strand%2u==0u);
  let across = select(side,cos(angle),rung);
  let winding = along*tau*6.+tau*h+.43*t;
  let cable = select(.22,.024,rung)*(.26+.74*j);
  let radius = across*(1.12+.09*sin(along*tau*3.-.31*t)+.076*level)+cable*cos(winding);
  let pos = helixPoint(along,radius,cable*sin(winding),t);
  let blue = mix(vec3f(.012,.14,1.),vec3f(.02,1.,.79),.5+.5*cos(winding+.7));
  let amber = mix(vec3f(1.,.053,.009),vec3f(1.,.72,.13),.5+.5*sin(winding));
  let railColor = mix(blue,amber,smoothstep(-.23,.23,across));
  let binding = mix(vec3f(.1,.47,.97),vec3f(1.,.39,.075),smoothstep(-.11,.11,across));
  let scan = .5+.48*sin(.76*t);
  let d = (along-scan)*19.;
  let excite = exp(-d*d);
  let end = 1.-smoothstep(.79,1.,abs(2.*along-1.));
  let gain = select(.7,.38+.39*abs(across),rung)*end*(1.+1.9*excite);
  let normal = turn(vec2f(.06,.32+.1*across),helixRoll(t));
  let pigment = mix(select(railColor,binding,rung),vec3f(.83,.97,1.),.43*excite);
  return MorphPoint(pos,pigment,normal,gain);
}

// One parametric flower is sampled by both the GPU particle pass and a
// translucent surface. Petal outlines and veins stay registered in 3D.
struct Petal {
  xyz: vec3f,
  tint: vec3f,
  outward: vec2f,
}
fn opening(t: f32) -> f32 {
  // Allow the same fixed form to be explored outside the flowering chapter.
  return 1.-smoothstep(111.,118.,t)*(1.-smoothstep(120.,135.,t));
}
fn petalPoint(id: u32, s: f32, across: f32, t: f32) -> Petal {
  let tier = f32(id/8u);
  let rank = f32(id%8u);
  let seed = random(id+481u);
  let time = scene.score.w;
  let unfurl = smoothstep(.074*tier,.82+.074*tier,opening(time));
  let bloom = .65+.35*unfurl;
  let turnAngle = tau*(rank+.47*tier)/8.+.116*t+.14*sin(.31*t+.47*tier);
  let flutter = sin(4.7*s-.61*t+rank*.785+.71*tier);
  let wave = .13*flutter+.059*sin(10.*s+2.*turnAngle-.6*t);
  let width = 2.*sqrt(max(0.,s*(1.-s)))*(.4+1.12*s)*across;
  let length = 3.74-.87*tier+.24*(seed-.5);
  let radius = .14+s*length*bloom + .085*s*flutter;
  let breadth = width*(1.16-.24*tier)*(.57+.43*unfurl);
  let sweep = s*(.3+.10*tier+.15*sin(.4*t))+.15*width*width;
  let dir = turn(vec2f(1.,0.),turnAngle+sweep);
  let xy = dir*radius+vec2f(-dir.y,dir.x)*breadth;
  let height = (.19+.29*tier)*sin(s*3.141593)+s*(.44*tier-.27)+.48*width*width
    +wave*s+.16*width*sin(3.*s+rank)+1.62*(1.-unfurl)*s;
  let tilt = -.31+.31*sin(.14*t);
  let xyz = vec3f(xy.x,turn(vec2f(xy.y,height),tilt));
  let gold = vec3f(1.,.41,.039);
  let sunset = mix(vec3f(1.,.019,.15),vec3f(.47,.025,1.),smoothstep(.43,.99,s));
  let dawn = mix(vec3f(1.,.069,.018),vec3f(1.,.27,.53),smoothstep(.42,.93,s));
  let opal = mix(vec3f(.065,.19,1.),vec3f(.025,1.,.81),smoothstep(.45,1.,s));
  let season = smoothstep(131.,144.,time)*(1.-smoothstep(149.,161.,time));
  let night = smoothstep(156.,169.,time);
  let pigment = mix(mix(sunset,dawn,season),opal,night);
  let rim = mix(vec3f(.063,.53,1.),vec3f(1.,.55,.29),smoothstep(.15,1.56,tier+season));
  let tint = mix(mix(gold,pigment,smoothstep(.04,.44,s)),rim,.76*smoothstep(.69,.98,s));
  return Petal(xyz,tint,dir);
}
fn flower(strand: u32, angle: f32, h: f32) -> MorphPoint {
  let id = (strand/16u)*2u+strand%2u;
  let s = .5-.5*cos(angle);
  let depth = select(.19+.8*h,1.,strand%16u<2u);
  let across = select(-depth,depth,sin(angle)>0.);
  let petal = petalPoint(id,s,across,scene.viewport.w);
  let envelope = sin(3.141593*s);
  let normal = vec2f(-petal.outward.y,petal.outward.x)*(.014+.24*envelope);
  return MorphPoint(petal.xyz,petal.tint,normal,(.38+.46*envelope)*smoothstep(0.,.11,s));
}

// Each translucent membrane uses WebGPU instancing. The vertex shader
// unfolds a 32 by 16 grid, with independent inclination for the outer petals.
struct PetalPixel {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) ink: vec3f,
  @location(2) world: vec3f,
  @location(3) factor: f32,
  @location(4) @interpolate(flat) kind: u32,
}
// Smaller flowers open in the distance in two waves. Render these and the
// butterflies on lighter grids in the same pass as the central petals.
fn satellite(index: u32, s: f32, y: f32, t: f32) -> PetalPixel {
  let n = index/16u;
  let m = f32(n/2u);
  let seed = random(n+190u);
  let side = select(-1.,1.,n%2u==0u);
  let small = m>1.5;
  let cue = select(133.+m*4.,158.+(m-2.)*5.,small)+2.*seed;
  let open = smoothstep(cue,cue+6.,scene.score.w);
  let wobble = .41*sin(.14*t+6.*seed);
  let rise = select(-1.,1.,(n/2u+n)%2u==0u);
  let x = side*select(5.52+.55*m+wobble,4.76+.97*seed,small);
  let h = rise*select(1.71+1.41*seed,4.12+.48*seed,small);
  let center = vec3f(x,h+.43*sin(.37*t+2.*m),-2.56+1.4*cos(.14*t+f32(n)));
  let pt = petalPoint(index%16u,s,y,t*(.57+seed*.5));
  let p = vec3f(turn(pt.xyz.xy,seed*tau)*smoothstep(0.,.12,s),pt.xyz.z);
  let tilt = vec3f(p.x,turn(p.yz,.78*sin(.21*t+seed*8.)));
  let lean = turn(tilt.xz,.67*cos(.22*t+f32(n)));
  let scale = select(.27+.14*seed,.12+.12*seed,small);
  let pos = center+vec3f(lean.x,tilt.y,lean.y)*scale*(.15+.85*open);
  let rim = mix(vec3f(.097,.82,1.),vec3f(1.,.049,.32),seed);
  let color = mix(mix(vec3f(1.,.46,.06),rim,smoothstep(.03,.81,s)),pt.tint,.34);
  let gain = open*scene.bloom*select(1.36,.95,small);
  return PetalPixel(scene.clip*vec4f(pos,1.),vec2f(s,y),color,pos,gain,1u);
}

fn swallowtail(index: u32, s: f32, y: f32, t: f32) -> PetalPixel {
  // Four swept patches hinge about the body. Upper and lower wings keep
  // a small phase offset, and the outer edge flexes behind the leading edge.
  let id = index/4u;
  let seed = random(183u+id);
  let side = select(-1.,1.,index%2u==0u);
  let top = index%4u<2u;
  let phase = seed*tau+t*(6.4+3.1*seed);
  let flap = .32+.82*sin(phase+.42*y-.93*s+select(-.44,0.,top));
  let reach = select(.74,1.14,top);
  let sweep = select(-.72,.69,top);
  let edge = sqrt(max(0.,s*(1.-s)))*(.66+.62*s)*y;
  let forward = sweep*s+edge;
  let span = reach*s-.23*edge*edge+.08*abs(y);
  let wing = vec3f(side*span*cos(flap),forward,span*sin(flap));
  let along = fract(.026*t+.934*seed);
  let orbit = f32(id)*2.39996+.26*t+.31*sin(.32*t+6.*seed);
  let radius = 3.48+3.79*along+1.1*sin(.24*t+6.*seed);
  let path = turn(vec2f(radius,0.),orbit);
  let center = vec3f(path*vec2f(1.15,.71),2.65*sin(orbit+.21*t)+.18);
  let bank = .73*sin(.68*t+f32(id));
  let scale = .096+.18*random(842u+id);
  let pos = center+vec3f(turn(wing.xy,orbit+bank),wing.z)*scale;
  let warm = mix(vec3f(1.,.091,.16),vec3f(1.,.76,.18),s);
  let cool = mix(vec3f(.24,.072,1.),vec3f(.064,1.,.81),s);
  let ink = mix(warm,cool,smoothstep(.38,.57,seed));
  let life = smoothstep(.02,.24,along)*(1.-smoothstep(.76,1.,along));
  let gain = life*(scene.seraph+scene.bloom)*smoothstep(87.,105.,scene.score.w);
  return PetalPixel(scene.clip*vec4f(pos,1.),vec2f(s,y),ink,pos,gain,2u);
}

@vertex fn membrane(@builtin(vertex_index) v: u32, @builtin(instance_index) index: u32) -> PetalPixel {
  let corner = array<vec2f,6>(vec2f(0,0),vec2f(1,0),vec2f(1,1),vec2f(0,0),vec2f(1,1),vec2f(0,1))[v%6u];
  let cell = v/6u;
  let cols = select(16u,32u,index < 24u);
  let uv = (vec2f(f32(cell%cols),f32(cell/cols))+corner)/vec2f(f32(cols),f32(cols/2u));
  let s = .5-.5*cos(uv.x*3.141593);
  let y = 2.*uv.y-1.;
  let id = index%24u;
  let t = scene.viewport.w;
  if (index >= 152u) { return swallowtail(index-152u,s,y,t); }
  if (index >= 24u) { return satellite(index-24u,s,y,t); }
  let pt = petalPoint(id,s,y,t);
  let pos = pt.xyz;
  return PetalPixel(scene.clip*vec4f(pos,1.),vec2f(s,y),pt.tint,pos,scene.bloom,0u);
}
@fragment fn silk(pixel: PetalPixel) -> @location(0) vec4f {
  let t = scene.viewport.w;
  let s = pixel.uv.x;
  let y = pixel.uv.y;
  let n = normalize(cross(dpdx(pixel.world),dpdy(pixel.world))+vec3f(0.,0.,1.e-10));
  let facing = abs(dot(n,normalize(vec3f(.31,.43,1.))));
  let rim = pow(1.-facing,3.);
  let veins = y*10.+1.2*sin(3.*s+2.*y)+.18*sin(12.*s+4.*y-.36*t);
  let veinLight = .5+.5*cos(tau*veins);
  let filigree = pow(veinLight,13.)*smoothstep(.0,.45,s);
  let light = .5+.5*cos(s*10.+abs(y)*1.8-1.42*t);
  let edge = exp(-48.*(1.-abs(y)))+exp(-33.*(1.-s));
  let pigment = mix(pixel.ink,vec3f(.63,.77,1.),.19*rim+.17*edge);
  if (pixel.kind == 2u) {
    let wingLight = .18+.48*rim+1.01*edge+1.12*filigree+.68*pow(1.-s,3.);
    return vec4f(mix(pixel.ink,vec3f(1.),.21*edge)*pixel.factor*wingLight,1.);
  }
  let lum = .044+.055*light+.1*rim+.32*edge+.053*filigree+.35*exp(-9.*s);
  let nectar = select(0.,.84*exp(-11.*s),pixel.kind == 1u);
  let tissue = pigment*(lum*smoothstep(.04,.31,s));
  return vec4f((tissue+vec3f(1.,.51,.063)*nectar)*pixel.factor,1.);
}
