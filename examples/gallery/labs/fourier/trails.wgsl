// Analytic light trails. Each instance is a tapered triangle strip in world
// space. Sample its history in track time so pauses and seeks are lossless.
struct TrailSample {
  xyz: vec3f,
  energy: vec3f,
  width: f32,
}
const honey = vec3f(1.,.34,.029);
const iceBlue = vec3f(.046,.63,1.);
const rose = vec3f(1.,.062,.22);

fn polarJet(id: u32, t: f32, tail: f32, seed: vec3f) -> TrailSample {
  let signY = select(-1.,1.,id%2u==0u);
  let speed = .19+.27*seed.z;
  let age = fract(t*speed+seed.x)-tail*(.26+.26*seed.y);
  let s = max(0.,age);
  let wide = pow(seed.y,3.);
  let angle = tau*seed.z+5.2*s-.66*t+1.6*wide;
  let jet = vec2f(cos(angle),sin(angle));
  let waist = .064+.6*exp(-16.*s)+s*(.19+wide*1.52);
  let bow = .19*sin(6.7*s-.61*t)*s;
  let pos = vec2f(waist*jet.x+bow, signY*(1.56+s*6.8));
  let roll = .24+.084*sin(.17*t);
  let color = mix(vec3f(.08,.26,1.),vec3f(.17,.95,1.),seed.z);
  let plasma = mix(vec3f(1.,.36,.096),color,smoothstep(.02,.38,s));
  let mask = smoothstep(.008,.1,age)*(1.-smoothstep(.42,.99,age));
  let ignition = .09+.91*smoothstep(1.,6.,scene.viewport.z);
  let gain = mask*scene.form.w*ignition*(.24+.42*scene.energy.w);
  return TrailSample(vec3f(turn(pos,roll),waist*jet.y),plasma*gain,1.3+seed.z*3.2);
}

fn courier(id: u32, t: f32, tail: f32, seed: vec3f) -> TrailSample {
  let side = select(-1.,1.,id%2u==0u);
  let age = fract(.156*t+seed.x)-tail*(.08+.14*seed.y);
  let s = select(age,1.-age,side<0.);
  let phase = seed.y*tau+tau*(5.6*s-.23*t);
  let spread = .23+.49*seed.z;
  let rail = 1.12+.09*sin(s*tau*3.-.31*t);
  let pos = helixPoint(s,side*rail+cos(phase)*spread,sin(phase)*spread*.69,t);
  let mask = smoothstep(.06,.18,age)*(1.-smoothstep(.77,.94,age));
  let tint = select(vec3f(.097,.76,1.),vec3f(1.,.51,.073),side>0.);
  let power = mask*(.32+.31*seed.y)*scene.dna;
  return TrailSample(pos,mix(tint,vec3f(1.),.14)*power,1.9+seed.z*2.7);
}

fn feeler(id: u32, t: f32, tail: f32, seed: vec3f) -> TrailSample {
  let side = select(-1.,1.,id%2u==0u);
  let s = 1.-tail;
  let curl = sin(.96*t+side*.62);
  let x = .044+.12*s+(.68+.109*curl)*s*s+.053*sin(tau*s)*s-.15*pow(s,14.);
  let y = .23+1.62*s+.24*sin(3.8*s)+.12*curl*s*s+.1*pow(s,12.);
  let antenna = vec3f(side*x,y,.3+.26*s)+.024*(seed-.5);
  let ring = vec3f(cos(s*40.+seed.x*tau),0.,sin(s*40.+seed.x*tau));
  let thorax = vec3f(.094*sin(t)*(1.-s),-1.25+s*1.73,.31)
    +ring*(.009+.095*s)*(.86+.14*sin(82.*s));
  let trunk = id>=8u;
  let color = mix(honey,vec3f(1.,.91,.54),s);
  return TrailSample(select(antenna,thorax,trunk),color*scene.seraph*select(.54,.24*s,trunk),select(2.6,3.8,trunk));
}

fn butterflyDust(id: u32, t: f32, tail: f32, seed: vec3f) -> TrailSample {
  let side = select(-1.,1.,id%2u==0u);
  let age = fract(seed.x+t*(.098+.13*seed.y))-tail*(.22+.15*seed.y);
  let s = max(0.,age);
  let high = seed.z>.44;
  let a = 1.3+seed.z*2.4+.68*sin(t*.4);
  let radius = select(1.71,2.4,high)+s*4.85;
  let x = side*radius*(.89+.17*sin(a+1.36*s));
  let y = select(-1.,1.,high)*(.17+seed.y*1.05+2.7*sin(s*2.97+.1)*seed.z)
    +s*.67*sin(4.3*s+a+t*.29);
  let pos = vec3f(x,y,1.65*sin(4.9*s+a)-.71);
  let tint = mix(rose,vec3f(.017,.84,1.),smoothstep(.05,.81,seed.y));
  let mask = smoothstep(.04,.31,age)*(1.-smoothstep(.58,.98,age));
  return TrailSample(pos,tint*mask*scene.seraph*(.12+.36*seed.z),1.9+2.4*seed.z);
}

fn stamen(id: u32, t: f32, tail: f32, seed: vec3f) -> TrailSample {
  let a = f32(id)*2.399963+.116*t;
  let s = 1.-tail;
  let h = .46+.53*seed.x;
  let r = h*s*(.42+.53*s)+.027*s*sin(.4*t+a);
  let tip = turn(vec2f(r,0.),a+.57*s);
  let pos = vec3f(tip.x,turn(vec2f(tip.y,s*(1.32-.69*h)),-.31+.31*sin(.14*t)));
  let color = mix(honey,vec3f(1.,.77,.27),seed.y);
  return TrailSample(pos,color*scene.bloom*(.35+.32*seed.z),2.3+seed.x*1.8);
}

fn pollen(id: u32, t: f32, tail: f32, seed: vec3f) -> TrailSample {
  let age = fract(seed.x+t*(.084+.094*seed.z))-tail*(.024+.103*seed.x);
  let s = max(0.,age);
  let a = f32(id)*2.399963+.096*t+.83*s+.37*sin(6.2*s+seed.y*tau);
  let path = turn(vec2f(.59+(5.2+seed.x*4.6)*s,0.),a);
  let pos = vec3f(path,1.09+(seed.y-.5)*5.3*s);
  let iris = mix(rose,iceBlue,smoothstep(146.,165.,scene.score.w));
  let color = mix(vec3f(1.,.62,.084),iris,seed.x);
  let mask = smoothstep(.018,.36,age)*(1.-smoothstep(.68,1.,age));
  return TrailSample(pos,color*mask*scene.bloom*(.27+.30*seed.z),1.9+5.7*pow(seed.y,3.));
}

fn sparks(tail: f32, seed: vec3f) -> TrailSample {
  // A fan of curving sparks crosses the image at chapter boundaries. The
  // launch time and curvature are independent for every particle.
  let progress = (scene.burst-.81*seed.z-tail*(.28+.47*seed.y))/(2.2+1.47*seed.x);
  let s = clamp(progress,0.,1.);
  let a = seed.x*tau+(1.-s)*(.34+.68*seed.y);
  let r = .31+(5.1+6.6*seed.y)*(1.-pow(1.-s,2.));
  let pos = vec3f(turn(vec2f(r,0.),a),.31+sin(11.*seed.z)*s*1.43);
  let color = mix(vec3f(1.,.56,.12),iceBlue,smoothstep(.37,.84,seed.z));
  let gain = smoothstep(.03,.24,s)*(1.-smoothstep(.35,1.,s));
  return TrailSample(pos,color*(.21+.53*seed.x)*gain,2.3+3.4*seed.z);
}

fn sampleTrail(family: u32, id: u32, tail: f32, seed: vec3f) -> TrailSample {
  let t = scene.viewport.w;
  switch family {
    case 0u: { return polarJet(id,t,tail,seed); }
    case 1u: { return courier(id,t,tail,seed); }
    case 2u: { return feeler(id,t,tail,seed); }
    case 3u: { return butterflyDust(id,t,tail,seed); }
    case 4u: { return stamen(id,t,tail,seed); }
    case 5u: { return pollen(id,t,tail,seed); }
    default: { return sparks(tail,seed); }
  }
}

struct TrailPixel {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) ink: vec3f,
  @location(2) falloff: f32,
}
@vertex fn trailVertex(@builtin(vertex_index) v: u32, @builtin(instance_index) index: u32) -> TrailPixel {
  let family = index/512u;
  let id = index%512u;
  let seed = vec3f(random(id+394u),random(id+761u),random(id+1301u));
  // Extend one section ahead of the head for a rounded light source.
  let tail = (f32(v/2u)-1.)/40.;
  let side = select(-1.,1.,v%2u==0u);
  let sample = sampleTrail(family,id,max(0.,tail),seed);
  let next = sampleTrail(family,id,max(0.,tail)+.001,seed);
  let p = scene.clip*vec4f(sample.xyz,1.);
  let q = scene.clip*vec4f(next.xyz,1.);
  let screen = scene.viewport.xy;
  let axis = (p.xy*q.w-q.xy*p.w)*screen;
  let normal = vec2f(-axis.y,axis.x)/max(.00001,length(axis));
  let anchor = family==2u || family==4u;
  let tip = exp(-800.*max(0.,tail)*max(0.,tail));
  let taper = select(1.-.77*tail,1.,anchor);
  let width = sample.width*(taper+.61*tip)*clamp(min(screen.x*1.24,screen.y)/900.,.54,2.1);
  let tangent = vec2f(normal.y,-normal.x);
  let offset = 2.*width*(side*normal+select(0.,1.,tail<0.)*tangent)/screen;
  let fade = smoothstep(.54,2.3,p.w)*select(1.-tail,1.,anchor);
  return TrailPixel(p+vec4f(offset*p.w,0.,0.),vec2f(side,tail),sample.energy*fade,select(1.,.51,anchor));
}
@fragment fn trailLight(pixel: TrailPixel) -> @location(0) vec4f {
  let d = pixel.uv.x*pixel.uv.x;
  let a = pixel.uv.y;
  let head = exp(-12.*d-select(2400.,18500.,a<0.)*a*a);
  let shaft = (.79*exp(-28.*d)+.16*exp(-4.8*d))*smoothstep(-.021,.003,a);
  return vec4f(pixel.ink*(3.5*head+shaft*pixel.falloff),1.);
}
