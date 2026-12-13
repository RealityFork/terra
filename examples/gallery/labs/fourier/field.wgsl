struct Scene {
  clip: mat4x4f,
  viewport: vec4f, // width, height, audio time, movement time
  energy: vec4f,   // bass, body, air, phrase energy
  form: vec4f,
  score: vec4f,    // columns, rows, analysis rate, garden time
  fronts: array<vec4f,4>, // direction.xy, gain, signed inverse width
  seraph: f32,
  dna: f32,
  bloom: f32,
  burst: f32,
};
struct Particle {
  point: vec4f,
  tint: vec4f,
};
@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var spectrum: texture_2d<f32>;
@group(0) @binding(2) var linearClamp: sampler;
@group(0) @binding(3) var<storage, read_write> particles: array<Particle>;
const tau = 6.28318530718;

fn random(seed: u32) -> f32 {
  var n = seed * 747796405u + 2891336453u;
  n = ((n >> ((n >> 28u) + 4u)) ^ n) * 277803737u;
  return f32((n >> 22u) ^ n) / 4294967296.;
}
fn turn(p: vec2f, a: f32) -> vec2f {
  let s = sin(a);
  let c = cos(a);
  return vec2f(c*p.x-s*p.y, s*p.x+c*p.y);
}
fn band(f: f32, t: f32) -> f32 {
  let uv = (vec2f(f*(scene.score.x-1.),t*scene.score.z)+.5)/scene.score.xy;
  return textureSampleLevel(spectrum,linearClamp,uv,0).r;
}
fn strandColor(x: f32, wave: f32, form: vec4f) -> vec3f {
  let cold = mix(vec3f(.012,.22,1.),vec3f(.025,1.,.84),smoothstep(.06,.47,x));
  let hot = mix(vec3f(1.,.066,.018), vec3f(1.,.55,.106),smoothstep(.61,.96,x));
  let rim = mix(cold,hot,smoothstep(.53,.71,x));
  let tide = mix(vec3f(.28,.023,.8),vec3f(1.,.09,.12),smoothstep(.04,.77,x));
  let flare = mix(tide,vec3f(1.,.57,.14),smoothstep(.42,.91,wave));
  let knot = mix(vec3f(.052,.31,1.),vec3f(.81,.125,1.),smoothstep(.25,.85,x));
  return rim*form.x + flare*form.y + knot*form.z;
}

// A Mexican hat wavelet on the unit circle. Its bright positive crest and
// two shallow troughs pass each point together. Interference is local.
fn packet(axis: vec2f, fin: f32) -> vec2f {
  var result = vec2f(0.);
  for (var n = 0; n < 4; n++) {
    let wave = scene.fronts[n];
    let d = axis-wave.xy;
    let x2 = dot(d,d)*wave.w*wave.w;
    let envelope = wave.z*exp(-.5*x2);
    let tail = dot(axis, turn(wave.xy,-.54*sign(wave.w)-.14*fin));
    let afterglow = wave.z*smoothstep(.72,1.,tail);
    result += vec2f(envelope+.38*afterglow, (1.-x2)*envelope);
  }
  return vec2f(min(1.45,result.x),tanh(1.3*result.y));
}

fn lensRadius() -> f32 {
  let f = length(vec3f(scene.clip[0].y,scene.clip[1].y,scene.clip[2].y));
  let radius = 1.62;
  let d = scene.clip[3].w;
  return f*radius/sqrt(d*d-radius*radius);
}

// Evaluate at the audio clock instead of integrating from the previous frame.
// Each strand travels through a time-delayed slice of the spectrogram.
@compute @workgroup_size(128)
fn synth(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= arrayLength(&particles)) { return; }
  let strand = i / 1024u;
  let group = strand % 3u;
  let fiber = strand%16u < 2u;
  let h = random(strand+17u);
  let j = random(strand+919u);
  let a = select(random(i+37717u),.5,fiber);
  let b = random(i+6013u);
  let c = random(i+953u);
  let seed = select(vec3f(a,b,c)*2.-1.,vec3f(0.),fiber);
  let t = scene.viewport.w;
  let bass = scene.energy.x;
  let body = scene.energy.y;
  let air = scene.energy.z;
  let phrase = scene.energy.w;
  // Unfurl in pairs. A staggered handoff lets individual vanes emerge while
  // the source shape is still legible. Retain the ratios of the other forms.
  let pair = strand/2u;
  let layer = random(pair+827u);
  let order = .72*(1.-layer)+.28*random(pair+335u);
  let start = .54*order;
  let cuts = smoothstep(vec3f(start),vec3f(start+.46),
    vec3f(scene.dna+scene.seraph+scene.bloom,scene.seraph+scene.bloom,scene.bloom));
  let base = 1.-cuts.x;
  let form = scene.form*(base/max(.00001,dot(scene.form,vec4f(1.))));
  let dna = cuts.x-cuts.y;
  let seraph = cuts.y-cuts.z;
  let bloom = cuts.z;
  let eclipse = form.w;
  let crossing = 2.*(1.-base*base-dna*dna-seraph*seraph-bloom*bloom);
  let phase = f32(group)*tau/3.;
  let u = fract((f32(i%1024u)+a)/1024.+h+.024*t*(.83+.34*j));
  let angle = tau*u;
  let freq = .5-.493*cos(angle);
  let delay = h*h*.84;
  let now = scene.viewport.z;
  let amp = band(freq,now-delay);
  let prev = band(freq,now-delay-.074);
  let nearby = .5*(band(freq-.015,now-delay)+band(freq+.015,now-delay));
  let level = smoothstep(.10,.82,(.48*amp+.22*prev+.30*nearby)*(1.+.8*freq*freq));
  let transient = max(0.,amp-prev);
  let power = level-.46;
  let wave = .5+.5*cos(angle*3.+phase+.49*t);
  let curl = sin(angle*3.-.69*t+phase+.53*sin(2.*angle+.4*t));
  // A denser spine inside each spray of particles traces the fine filaments.
  let thread = 1.-smoothstep(.07,.22,j);
  let fin = 2.*h-1.+.038*sin(13.*h*tau);
  let spin = angle*2.+phase+.34*t+fin*(.84+.63*body);
  let sweep = angle+.31*fin+.17*phase;
  // Harmonics create broad folds. Energy in individual frequency bands
  // displaces the finer strands, then moves outwards with the delayed copies.
  let harmonics = .13*bass*sin(4.*angle+.7*t+phase)
    + .087*body*sin(7.*angle-.44*t+fin)
    + .046*air*sin(13.*angle+.71*t+phase);
  let modulation = power*(.11+.056*air)+harmonics;
  let r = 2.28+.36*curl+.17*sin(5.*angle+.36*t+phase)+
    (.35+.33*wave)*cos(spin)+.12*fin+modulation;
  let p = vec3f(r*cos(angle),r*sin(angle),.67*sin(spin)+.51*sin(3.*angle+.49*t+phase)+.42*fin);
  let yz = turn(p.yz,.55+.26*sin(t*.24));
  let halo = vec3f(turn(vec2f(p.x*1.22,yz.x),.24+.17*cos(.18*t)),yz.y);
  let x = 2.*u-1.;
  let ribbon = 3.65*x-1.6*tanh(x)+.64*t+phase+1.93*fin;
  let z = 1.24*sin(ribbon)+1.16*fin+.4*cos(2.*angle-t*.31);
  let y = (.99+.15*level)*cos(ribbon)+.56*sin(6.7*x-.46*t)+
    .51*sin(3.2*x+.41*t+phase)+.64*x+.28*fin+.73*modulation;
  let tide = vec3f(x*5.2,y,z);
  let twist = 3.*angle+phase*.36+.38*t+fin*.64;
  let lobe = 2.08+.28*cos(twist)+.26*fin+modulation;
  let knot = vec3f(1.78*lobe*cos(angle),lobe*sin(2.*angle)+.43*sin(twist),
    1.3*sin(angle)+.85*cos(twist)+.43*fin);
  // Eclipse. Two differential orbits skim the horizon. The third family
  // traces arched magnetic loops between successive Fourier lobes.
  let orbit = angle+.094*t/(.4+h)+.32*sin(angle*2.+t*.12+phase);
  let ray = vec2f(cos(orbit),sin(orbit));
  // Evaluate the wave on the curve the light follows, including the shear
  // of the orbits. Crossfade fields rather than interpolating wrapped phases.
  var ripple = vec2f(0.);
  if (base > eclipse) {
    ripple = (base-eclipse)*packet(vec2f(cos(sweep),sin(sweep)),fin);
  }
  if (eclipse > 0.) {
    ripple += eclipse*packet(turn(ray,.22*fin),fin);
  }
  if (seraph > 0.) {
    ripple += seraph*packet(turn(vec2f(cos(angle),sin(angle)),.48*fin),fin);
  }
  var extra = MorphPoint(vec3f(0.),vec3f(0.),vec2f(0.),1.-dna-bloom);
  if (dna > 0.) {
    let along = dnaAxis(strand,u);
    let tangent = tau*along;
    ripple += dna*packet(vec2f(cos(tangent),sin(tangent)),fin);
    let pt = helix(strand,along,angle,h,j,level);
    extra.xyz += dna*pt.xyz;
    extra.tint += dna*pt.tint;
    extra.lift += dna*pt.lift;
    extra.gain += dna*pt.gain;
  }
  if (bloom > 0.) {
    let theta = angle+f32((strand/16u)*2u+strand%2u)*.785398;
    ripple += bloom*packet(vec2f(cos(theta),sin(theta)),fin);
    let pt = flower(strand,angle,h);
    extra.xyz += bloom*pt.xyz;
    extra.tint += bloom*pt.tint;
    extra.lift += bloom*pt.lift;
    extra.gain += bloom*pt.gain;
  }
  let crest = ripple.x;
  let bend = ripple.y*(.72+.35*wave+.19*level);
  let filigree = .66*sin(3.*orbit-.24*t+3.*fin)+.34*sin(7.*orbit+.21*t-2.*fin);
  let shell = 1.72 + h*h*(1.1+.63*filigree+.53*body)+.05*level+.12*harmonics;
  let arch = vec3f(ray*shell,.56*filigree+fin*.32);
  let radius = 1.78 + 5.3*h*h+.22*filigree*fin+.14*power;
  let lift = .28*sin(2.*orbit+.3*t+phase+fin*3.)+.15*filigree+modulation;
  let disk = vec3f(radius*ray.x,-.20*radius*ray.y+lift*(.41+h),radius*ray.y);
  let path = select(disk,arch,group == 0u);
  let roll = .24+.084*sin(.17*t);
  let nova = vec3f(turn(path.xy,roll),path.z);
  // Seraph. Pairs of folded loops share a root and split into a fan of
  // sweeping upper vanes and shorter curved plumes. The return strand sits
  // behind the outward strand, tracing a narrow three-dimensional blade.
  var wingLift = vec2f(0.);
  var wing = vec3f(0.);
  var plumage = vec3f(0.);
  var sheen = 0.;
  if (seraph > 0.) {
    let side = select(-1.,1.,strand%2u==0u);
    let upper = pair%3u != 0u;
    let blade = floor(layer*11.)/10.;
    let vane = .78*blade+.22*layer;
    let s = .5-.5*cos(angle);
    let sweepArc = sin(angle);
    let beat = t*.61-3.2*s+2.7*vane;
    let sway = .33*sin(beat)+.14*sin(2.*beat+.8*side);
    let crown = sin(s*tau*.5);
    let hollow = sin(s*tau);
    let curlTip = sin(6.*s+.29*t+5.*vane);
    let reach = select(1.05+2.44*vane,3.54+1.03*sin(2.5*vane)+.37*vane,upper);
    let rise = select(-3.23+2.57*vane,-.56+3.26*vane,upper);
    let axis = vec2f(reach,rise);
    let grain = .5+2.4*(layer-vane)+.26*curlTip;
    let bladeWidth = .29+.17*grain+.13*body;
    let arc = select(vec2f(.7,-.16),vec2f(-.22,.55+.33*vane),upper);
    let spine = axis*s + arc*crown + vec2f(.12,.29)*hollow;
    let crossAxis = normalize(vec2f(-rise,reach));
    let offset = crossAxis*(sweepArc*bladeWidth*(.79+.2*curlTip)+s*(sway+.18*curlTip)
      +.44*modulation*crown + .05*sin(4.*angle+beat)*grain);
    let xy = spine+offset+vec2f(.05,.13*sweepArc);
    let zWing = sweepArc*(.49+.54*grain)+s*(.78*sin(beat+.35*side)+1.2*(vane-.5))-.31*s*s;
    wing = vec3f(side*xy.x,xy.y,zWing);
    wingLift = vec2f(side,1.)*crossAxis*(.06+.43*crown);
    let pearl = mix(vec3f(1.,.26,.025),vec3f(1.,.84,.47),1.-smoothstep(.0,.32,s));
    let flame = mix(vec3f(.91,.033,.31),vec3f(.21,.024,1.),smoothstep(.36,.79,s+.18*vane));
    let aurora = mix(vec3f(.022,.24,1.),vec3f(.035,1.,.78),smoothstep(.34,.83,vane+.22*sweepArc));
    plumage = mix(mix(pearl,flame,smoothstep(.15,.55,s)),aurora,
      smoothstep(.5,.91,s+.28*sweepArc+.16*vane));
    sheen = (.18+.92*crown+.11*s)*(.73+.34*vane+.23*sin(5.*vane+beat+angle));
  }
  var position = halo*form.x + tide*form.y + knot*form.z + nova*eclipse + wing*seraph + extra.xyz;
  // Preserve the volume through transitions between unrelated curves.
  position *= 1.+.39*(1.-dot(form,form)-seraph*seraph-dna*dna-bloom*bloom);
  let dust = smoothstep(.73,1.,j);
  let sparks = select(smoothstep(.947,1.,c),0.,fiber);
  let width = (.007+.052*wave+.014*level+sparks*.28)*(1.-.84*thread)
    +dust*(.58+.46*air);
  position += seed*width*mix(1.,.51+.61*h,eclipse);
  position += (.115-.084*eclipse-.076*dna-.09*bloom)*vec3f(sin(position.y*2.+t*.57),sin(position.z*2.+t*.53),cos(position.x*1.8-t*.44));
  let hue = .5+.36*cos(angle-.25+.30*sin(t*.17))+.16*sin(phase+.51*t)+.06*seed.x;
  let ember = mix(vec3f(1.,.066,.007),vec3f(1.,.64,.18),.5+.47*ray.x+.1*wave);
  let blue = mix(vec3f(.15,.021,.78),vec3f(.012,.65,1.),.5+.5*wave);
  let heat = mix(ember,blue,smoothstep(.28,.91,h+.17*ray.x-.06*filigree));
  var tint = strandColor(hue,wave,form)+heat*eclipse+plumage*seraph+extra.tint;
  let glint = pow(max(0.,cos(angle*5.+phase*.83-.93*t+fin*1.2)),8.);
  let impulse = pow(max(0.,cos(2.*angle-phase-t*1.42+.5*fin)),22.);
  let gleam = mix(vec3f(.65,.94,1.),vec3f(1.,.79,.49),smoothstep(.42,.68,hue));
  tint = mix(tint,gleam,.13*glint+.12*sparks+.34*thread*crest);
  let sparkle = pow(a,9.)*(.55+air+.65*transient);
  // Fade the ends before opening the Tide ribbon. DNA has its own end caps.
  let seam = mix(.996,.76,form.y);
  let edge = 1.-smoothstep(seam,1.,abs(x))*smoothstep(0.,.08,form.y);
  var strength = (.17+.31*wave+level*level*.92+sparkle)*(.6+.74*glint+.38*body);
  strength *= (1.-.7*dust)*(1.-.52*h)+.3*transient;
  strength *= .97 + thread*(.72+impulse*.87);
  strength *= 1.+crest*(.42+.94*thread+.38*level);
  strength *= mix(1.,(.62+.54*wave+.33*phrase)*(1.-.33*phrase*h*h),eclipse);
  var size = (1.17+.98*b+.42*level+sparkle*1.26)*(1.+.13*crest);
  if (fiber) {
    strength = (.27+.25*level+.21*wave+.15*glint)*(1.-.68*eclipse*h*h);
    size = 1.64;
  } else if (i%23u == 0u) {
    size *= 10.;
    strength *= .032;
  }
  strength *= extra.gain*edge*mix(1.,sheen,seraph)*(1.-smoothstep(.9,1.,h)*eclipse);
  // During the handoff the fast crossing points dissolve into warm dust.
  tint = mix(tint,vec3f(1.,.51,.19),.66*crossing);
  strength *= 1.-select(.84,.99,fiber)*crossing*crossing;
  let isStar = !fiber && i%17u == 1u;
  if (isStar) {
    position = vec3f(seed.x*8., seed.y*4.9, seed.z*5.)+.18*vec3f(sin(t*.4+31.*a),cos(t*.32+33.*b),0.);
    size = 1.1 + 2.8*pow(c,5.);
    strength = (.035+.28*pow(b,8.))*(.36+.84*air)*(.56+.44*cos(8.*b+t*(.4+c)));
  }
  // A transverse direction for each family. Project only the lateral
  // component so neither the focal distance nor the zoom can follow a beat.
  let normal = vec2f(cos(angle),sin(angle));
  let haloLift = turn(vec2f(normal.x*1.22,normal.y*cos(.55+.26*sin(t*.24))),.24+.17*cos(.18*t));
  let knotLift = vec2f(cos(2.*angle),.88*sin(angle));
  let discLift = select(vec2f(0.,.49+.18*h),ray*.46,group==0u);
  let lateral = haloLift*.39*form.x + vec2f(0.,.6)*form.y
    + knotLift*.47*form.z + turn(discLift,roll)*eclipse + wingLift*seraph + extra.lift;
  let shift = scene.clip*vec4f(lateral*bend,0.,0.);
  let projected = scene.clip*vec4f(position,1.);
  let clip = projected+vec4f(shift.xy,0.,0.)*select(1.,0.,isStar);
  let aspect = scene.viewport.x/scene.viewport.y;
  let dist = length(clip.xy*vec2f(aspect,1.))/max(.01,clip.w);
  let behind = smoothstep(-1.32,-.33,clip.w-scene.clip[3].w);
  let occulted = 1.-smoothstep(.998,1.004,dist/lensRadius());
  strength *= 1.-eclipse*behind*occulted;
  let scale = min(scene.viewport.y,scene.viewport.x*1.22)/900.;
  let depth = clamp(9.5/max(.01,clip.w),.46,2.4);
  // Sparse diffraction glints travel with the material. Reserve the sign of
  // the fourth component for these grains, never on a connected filament.
  let jewel = !fiber && !isStar && i%1223u==0u;
  let point = max(.9,select(size,25.+15.*b,jewel)*depth*scale);
  let intensity = strength*(.44+.56*depth)*min(1.,scale*scale*size*size);
  let shine = select(.34+.38*wave+2.35*crest*crest+.62*glint,
    -(.12+.63*glint+.82*crest*crest),jewel);
  particles[i] = Particle(vec4f(clip.xy/max(.01,clip.w),vec2f(point*2.)/scene.viewport.xy),
    vec4f(tint*intensity*smoothstep(.15,2.,clip.w),shine));
}

struct GrainOutput {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) color: vec4f,
};
@vertex fn grain(@builtin(vertex_index) i: u32, @location(0) p: vec4f, @location(1) color: vec4f) -> GrainOutput {
  let uv = array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(1,1),vec2f(-1,-1),vec2f(1,1),vec2f(-1,1))[i];
  return GrainOutput(vec4f(p.xy+p.zw*uv,.5,1.),uv,color);
}
@fragment fn light(pixel: GrainOutput) -> @location(0) vec4f {
  let r = dot(pixel.uv,pixel.uv);
  let k = max(0.,1.-r);
  if (pixel.color.a < 0.) {
    let v = abs(turn(pixel.uv,.17));
    let spikes = exp(-84.*min(v.x,v.y)-2.5*max(v.x,v.y));
    let shine = (4.*exp(-254.*r)+.82*spikes+.19*exp(-12.*r))*k*k;
    return vec4f(pixel.color.rgb*(-pixel.color.a)*shine,1.);
  }
  return vec4f(pixel.color.rgb*(.87*exp(-7.8*r)+.13*k*k)*k,1.);
}

// The first pair in each group of 16 strands is contiguous. Join the same
// projected samples as the grains so a wave has only one position and clock.
@group(0) @binding(4) var<storage, read> fibers: array<Particle>;
@vertex fn fiberVertex(@builtin(vertex_index) v: u32, @builtin(instance_index) pair: u32) -> GrainOutput {
  let base = ((pair / 2u)*16u + pair%2u)*1024u;
  let k = v/6u;
  let start = fibers[base+k];
  let end = fibers[base+(k+1u)%1024u];
  let screen = scene.viewport.xy;
  let delta = .5*(end.point.xy-start.point.xy)*screen;
  let len = length(delta);
  // Drop the link across Tide's open ends and culled samples at the near plane.
  if (len < .001 || len > max(18.,screen.y*.028)) {
    return GrainOutput(vec4f(2.,2.,.5,1.),vec2f(0.),vec4f(0.));
  }
  let uv = array<vec2f,6>(vec2f(0,-1),vec2f(1,-1),vec2f(1,1),vec2f(0,-1),vec2f(1,1),vec2f(0,1))[v%6u];
  let axis = delta/len;
  let width = max(3.2,min(screen.y,screen.x*1.22)/165.);
  let normal = vec2f(-axis.y,axis.x);
  let p = mix(start.point.xy,end.point.xy,uv.x)+2.*normal*uv.y*width/screen;
  let color = mix(start.tint,end.tint,uv.x);
  return GrainOutput(vec4f(p,.5,1.),uv,color);
}
@fragment fn fiberLight(pixel: GrainOutput) -> @location(0) vec4f {
  let d = pixel.uv.y*pixel.uv.y;
  return vec4f(pixel.color.rgb*pixel.color.a*(.87*exp(-47.*d)+.13*exp(-4.7*d)),1.);
}

struct Sky { @builtin(position) clip: vec4f, @location(0) uv: vec2f };
@vertex fn skyVertex(@builtin(vertex_index) i: u32) -> Sky {
  let p = array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3))[i];
  return Sky(vec4f(p,1.,1.),p);
}
// Smooth gas behind the grains. Evaluate in screen space to keep distant
// features still as the camera drifts around the particle field.
fn cloud(p: vec2f) -> f32 {
  let cell = vec2u(vec2i(floor(p)));
  let id = cell.x + 6733u*cell.y;
  let uv = fract(p);
  let u = uv*uv*(3.-2.*uv);
  return mix(mix(random(id),random(id+1u),u.x),
             mix(random(id+6733u),random(id+6734u),u.x),u.y);
}
// Radial scattering in two small HDR targets. Use every fourth actual
// projected emitter, including its visibility, tint and traveling wave.
// No prior-frame history means that jumping through the track is stable.
@group(0) @binding(5) var lightMap: texture_2d<f32>;

@vertex fn splatVertex(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> GrainOutput {
  let p = fibers[i*4u];
  let uv = array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(1,1),vec2f(-1,-1),vec2f(1,1),vec2f(-1,1))[v];
  let offset = 3.6*uv/vec2f(256.,160.);
  return GrainOutput(vec4f(p.point.xy+offset,.5,1.),uv,p.tint);
}
@fragment fn splat(pixel: GrainOutput) -> @location(0) vec4f {
  let k = max(0.,1.-dot(pixel.uv,pixel.uv));
  return vec4f(pixel.color.rgb*(.056*k*k),1.);
}

fn mapCoord(p: vec2f) -> vec2f {
  return p*vec2f(.5,-.5)+.5;
}
@fragment fn scatter(pixel: Sky) -> @location(0) vec4f {
  let delta = mapCoord(pixel.uv)-.5;
  var sum = vec3f(0.);
  // Integrate inwards along the line to the source. Weight nearby light
  // more heavily and compress the brightest crossings before accumulation.
  for (var i = 0; i < 40; i++) {
    let u = (f32(i)+.5)/40.;
    let uv = .5+delta*(1.-.84*u);
    let c = textureSampleLevel(lightMap,linearClamp,uv,0).rgb;
    sum += c*(1.-.72*u)/(1.+.32*c);
  }
  return vec4f(sum/40.,1.);
}

@fragment fn skyColor(pixel: Sky) -> @location(0) vec4f {
  let p = pixel.uv * vec2f(scene.viewport.x/scene.viewport.y,1.);
  let t = scene.viewport.w;
  let q = turn(p,-.24-.084*sin(.17*t));
  let g = p*vec2f(2.2,3.8)+vec2f(.012*t,.13);
  let wisp = cloud(g)+.5*cloud(2.3*g)+.25*cloud(5.5*g);
  let gas = smoothstep(.44,1.67,wisp);
  let mist = mix(vec3f(.002,.021,.043),vec3f(.035,.008,.014),smoothstep(-.4,.74,p.x));
  let base = mist*scene.form.x+vec3f(.028,.003,.022)*scene.form.y+vec3f(.012,.004,.046)*scene.form.z;
  let weight = exp(-1.6*dot(pixel.uv,pixel.uv));
  var color = vec3f(.0009,.0014,.0035)+weight*base*(.3+.66*gas+.38*scene.energy.y);
  if (scene.dna > 0.) {
    let axis = turn(p,-helixRoll(t));
    let ink = mix(vec3f(.002,.021,.063),vec3f(.052,.009,.021),smoothstep(-.4,.74,axis.x));
    color += ink*scene.dna*(.19+gas)*exp(-2.2*axis.y*axis.y);
  }
  if (scene.bloom > 0.) {
    let v = p/lensRadius();
    let r = length(v);
    let ray = cloud(normalize(v+vec2f(.00001))*23.+.11*t);
    let gold = vec3f(1.,.31,.016);
    let iris = mix(vec3f(.006,.026,.057),vec3f(.048,.002,.033),gas);
    color += scene.bloom*(iris*(.38+.69*gas)*weight+gold*(.11+ray)*exp(-1.9*r));
  }
  if (scene.seraph > 0.) {
    let v = p/lensRadius();
    let r = length(v);
    let star = vec3f(1.,.51,.19)*(.26*exp(-3.2*r)+1.4*exp(-13.*r));
    let mistWing = mix(vec3f(.064,.002,.023),vec3f(.003,.012,.087),smoothstep(.1,2.1,abs(v.x)));
    let flare = exp(-2.6*r)*(1.36*exp(-103.*abs(v.y))+.43*exp(-74.*abs(v.x)));
    let beams = (cloud(normalize(v+vec2f(1.e-6))*13.+.1*t)+.21)*exp(-1.98*r);
    color += scene.seraph*(star+mistWing*weight*(.27+1.1*gas)+vec3f(1.,.62,.26)*(flare+.25*beams));
  }
  if (scene.form.w > 0.) {
    let lens = lensRadius();
    let d = length(p)/lens;
    let a = atan2(q.y,q.x+.00001);
    let arc = vec2f(cos(a),sin(a));
    let rays = cloud(arc*11.+.05*t)*.65+cloud(arc*43.-.17*t)*.35;
    let wind = .52+.25*sin(5.*a-.16*t)+.18*sin(9.*a+.23*t)+.38*rays;
    let amber = vec3f(1.,.205,.039);
    let ice = vec3f(.052,.37,1.);
    let corona = mix(amber,ice,smoothstep(-.1,.94,arc.x+.16*wind));
    let atmosphere = mix(vec3f(.013,.004,.034),vec3f(.001,.028,.081),.5+.47*sin(2.*a));
    let fog = atmosphere*(.23+1.6*gas)*exp(-.39*d);
    let belt = abs(q.y)/lens;
    let midplane = mix(amber,ice,smoothstep(-.2,.65,q.x))*(.021*exp(-1.6*belt)+.09*exp(-13.*belt))*exp(-.54*d);
    let outer = max(0.,d-1.);
    let rim = abs(d-1.);
    let line = exp(-rim/max(.005,1.8/(scene.viewport.y*lens)));
    var prominence = 0.;
    for (var n = 0; n < 4; n++) {
      let front = scene.fronts[n];
      prominence += front.z*smoothstep(.86,1.,dot(front.xy,arc));
    }
    let flare = (.36+.46*wind+.52*scene.energy.w)*(.55+1.14*abs(arc.x))
      +min(prominence,1.3)*(.62+1.25*rays);
    let edge = (vec3f(.74,.58,.38)+corona)*1.46*line+corona*.26*exp(-rim*24.);
    let stream = corona*.29*exp(-outer*(4.7-2.2*wind))*(.15+.82*rays*rays);
    // Thin secondary images of the disk wrap around the shadow. Angle and
    // angular velocity differ on both sides, with the brightest edge on
    // the same moving arc as the particles.
    let bend = arc.y*arc.y;
    let branch = 1.+.061*bend+.006*sin(6.*a-.55*t)*bend;
    let halo = 1.+.224*bend+.028*sin(3.*a-.32*t)*bend;
    let soft = max(.003,1.45/(scene.viewport.y*lens));
    let caustic = exp(-abs(d-branch)/soft)+.51*exp(-abs(d-halo)/(soft*1.8));
    let echo = mix(amber,ice,.5+.49*arc.x)*(.13+.61*prominence+.19*rays)*caustic;
    let shoulder = vec2f(abs(q.x)/lens-1.09,q.y/lens);
    let fan = smoothstep(.72,1.05,d)*exp(-2.3*abs(shoulder.x)-58.*abs(shoulder.y));
    let causticGlow = mix(amber,ice,.5+.49*arc.x)*(.27*fan+.64*exp(-19.*length(shoulder)));
    let poles = abs(q.x)/lens;
    let jet = vec3f(.013,.24,1.)*exp(-poles*7.4)*smoothstep(.97,1.31,d)
      *(.03+.25*smoothstep(1.,6.,scene.viewport.z))*exp(-.53*outer);
    let shadow = smoothstep(.99,1.,d);
    color += scene.form.w*((fog+midplane+stream*flare+echo+jet)*shadow+(edge+causticGlow)*flare);
  }
  let shafts = textureSampleLevel(lightMap,linearClamp,mapCoord(pixel.uv),0).rgb;
  let mask = 1.-scene.form.w*(1.-smoothstep(.97,1.03,length(p)/lensRadius()));
  color += (.21+.24*gas)*mask*pow(shafts,vec3f(1.16))/(1.+shafts*1.35);
  return vec4f(color,1.);
}
