// Distances in the image plane are measured in photon-ring radii.
// Closed-form lens approximation for a nearly edge-on Keplerian disk.
// One projected orbit runs over the shadow and around both limbs of the disk.
struct Camera {
  viewport: vec2f,
  time: f32,
  approach: f32,
  roll: vec2f,
  tilt: f32,
  zoom: f32,
};
@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var turbulence: texture_2d<f32>;
@group(0) @binding(2) var linearRepeat: sampler;

@vertex fn screen(@builtin(vertex_index) n: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((n << 1u) & 2u), f32(n & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

fn spin(p: vec2f, a: f32) -> vec2f {
  let c = cos(a);
  let s = sin(a);
  return vec2f(c*p.x-s*p.y, s*p.x+c*p.y);
}

fn grain(p: vec2f) -> vec4f {
  return textureSample(turbulence, linearRepeat, p / 512.0) - 0.5;
}
fn bell(x: f32) -> f32 { return exp2(-x*x); }
fn hash(p: vec2f) -> vec3f {
  var a = fract(p.xyx * vec3f(.1031, .1030, .0973));
  a += dot(a, a.yxz + vec3f(33.33));
  return fract((a.xxy + a.yxx)*a.zyx);
}

// Evaluate a single star catalogue through the lens. Projecting the pixel
// footprint onto the two principal axes keeps subpixel arcs from flickering.
fn stars(source: vec2f, normal: vec2f, footprint: vec2f, freq: f32, phase: f32) -> vec3f {
  let g = spin(source,phase)*freq + vec2f(23.7, -17.3)*phase;
  let key = hash(floor(g) + phase);
  let pos = fract(g) - .22 - .56*key.xy;
  let n = spin(normal,phase);
  let d = vec2f(dot(pos,n), dot(pos,vec2f(-n.y,n.x)));
  let energy = pow(key.z, 7.);
  let size = .012 + .017*energy + .00082*freq;
  let aa = min(vec2f(.13), footprint*freq*.47);
  let width = sqrt(size*size + aa*aa);
  let distance = d/width;
  let point = exp2(-dot(distance,distance)) * (size*size/(width.x*width.y));
  let aura = bell(length(d)*9.) * .026;
  let color = mix(vec3f(.43,.58,1.),vec3f(1.,.85,.74),key.x);
  return color * (.00081 + .43*energy*energy) * (point + aura);
}

fn sky(p: vec2f, r: f32, px: f32) -> vec3f {
  // Signed impact parameter. The same star appears on opposite sides of the
  // critical circle, with opposite angular velocities and increasing stretch.
  let critical = 2.34 - .103*cam.approach;
  let inv = 1./max(.36,r-1.);
  let delta = r-critical;
  // A finite angular source rounds the peak magnification near alignment.
  let scaled = delta/.18;
  let shoulder = 1.46*bell(scaled);
  let tangent = delta*(1.+1.06*inv+shoulder)/max(r,1.);
  let radial = 1.+1.06*(critical-1.)*inv*inv+shoulder*(1.-1.38629436*scaled*scaled);
  let drift = .061*cam.time - .044*sin(cam.time*.5235988);
  let source = p*tangent + vec2f(.982,-.189)*drift;
  let normal = p/r;
  let footprint = vec2f(radial,abs(tangent))*px;
  let field = stars(source,normal,footprint,5.2,1.3)*.53
    + stars(source,normal,footprint,12.,3.1)*.78
    + stars(source,normal,footprint,20.,8.7)*.78
    + stars(source,normal,footprint,30.,.5)*.39;
  let clouds = grain(source*.85).x + grain(source*3.).y*.51 + grain(source*12.).z*.22;
  let dust = vec3f(.00188,.00126,.0036) * max(.17, .9 + clouds);
  let magnification = 1.+1.72*bell(delta/.285);
  return dust + field*magnification*smoothstep(.009,.051,abs(tangent));
}

// Each octave mixes a radial striation with an azimuthal eddy. The orbital
// period grows as r^1.5. Bounded shear keeps the filaments intact over long runs.
fn advect(direction: vec2f, orbit: f32) -> vec2f {
  let phase = .56*inverseSqrt(orbit*orbit*orbit);
  let age = 8.*sin((cam.time-6.)*.125)+6.;
  return spin(direction,-.18*cam.time-age*(phase-.18));
}

fn gas(radial: f32, d: vec2f) -> vec3f {
  let v = radial*7.6;
  let swirl = grain(d * 4.4 + vec2f(v * .18, v*.3)).xy;
  let warp = v + 1.28*swirl.y + .66*grain(d*12. + v*.6).x;
  let flow = vec2f(d.x*29. + d.y*17., warp + .45*d.y);
  let a = grain(flow * vec2f(1.,1.4));
  let b = grain(flow * vec2f(2.4,3.8) + a.xy*.52);
  let c = grain(flow * vec2f(5.2,8.3) + b.xy*.69);
  let l = grain(flow * vec2f(10.,19.) + c.zw);
  let thread = grain(vec2f(v*9. + d.x*.5, d.y*3.)).w;
  let clumps = dot(vec4f(a.x,b.y,c.z,l.x),vec4f(.74,.87,.85,.58));
  return vec3f(clumps, thread, swirl.x + a.z*.4);
}

// The last rays around the limb meet the foreground sheet at grazing
// incidence. Round that intersection in ray space, before sampling the gas.
fn roundedMin(a: f32, b: f32, k: f32) -> f32 {
  let d = max(0.,k-abs(a-b));
  return min(a,b)-.25*d*d/k;
}

fn surfaceHeight(x: f32, open: f32) -> f32 {
  return -.009-.088*open + (.021+.037*open)*min(x*x,1.25);
}

const innerOrbit = 1.22;

// Unproject a pixel onto one disk. x is the impact parameter along the
// major axis, z is signed depth in the disk. A streamline is x² + z² = R².
// The near side projects almost linearly. On the far side the lens limits
// the orbital radius a ray can reach, turning the ellipse up over the shadow.
fn orbitPoint(p: vec2f, r: f32, open: f32) -> vec2f {
  let side = abs(p.x);
  let nearSlope = .145+.046*open;
  let farSlope = max(.034,.06+.064*open);
  let chord = innerOrbit*innerOrbit-p.x*p.x;
  let nearDepth = sqrt(.5*(chord+sqrt(chord*chord+.148)));
  let tangentHeight = surfaceHeight(p.x,open) + nearSlope*nearDepth
    - .045*max(0.,side-1.28) - .044*smoothstep(.81,1.53,side);
  // A near ray clears the limb as it moves down the screen. Release
  // the deflection gradually so the front of a ring is a shallow arc.
  let nearHeight = (surfaceHeight(0.,open)+nearSlope*innerOrbit)*bell(.55*side)
    - .014*side*side;
  let v = p.y-mix(tangentHeight,nearHeight,smoothstep(.0,.36,-p.y));
  let foregroundSlope = nearSlope + .053*smoothstep(.032,.72,-p.y);
  let flatZ = v*mix(1./foregroundSlope,1./farSlope,smoothstep(-.024,.082,v));

  // Limit line-of-sight depth on the far side. At the tangent the
  // scale tends to one, so both sides have the same first derivative.
  let cap = max(0.,innerOrbit + (r-1.147-.009*open)*8.35);
  let capZ2 = max(.001,cap*cap-p.x*p.x);
  let farZ = max(0.,flatZ);
  let coupling = .59*farZ*sqrt(capZ2);
  let z = flatZ*sqrt(capZ2/(capZ2+farZ*farZ+coupling));
  return vec2f(p.x,z);
}

fn primaryDisk(p: vec2f, r: f32, open: f32) -> vec3f {
  let disk = orbitPoint(p,r,open);
  let radius = max(.01,length(disk));
  let dir = disk/radius;
  let side = abs(p.x);
  let right = smoothstep(-1.45,1.45,p.x);
  let front = 1.-smoothstep(-.12,.28,dir.y);
  let arc = smoothstep(.08,.72,dir.y);
  let orbit = max(innerOrbit,radius);
  // Angular magnification varies around a projected orbit. Keep phase
  // continuous at both tangents, slowing the knots as the path turns.
  let azimuth = spin(dir,dir.x*(.305*dir.y-.123));
  let matter = advect(azimuth,orbit);
  let v = p.y-surfaceHeight(p.x,open);
  let face = 1.-smoothstep(-.02,.04,v);
  let clear = mix(smoothstep(1.154,1.2,r),1.,face);

  // Every band, bright core and knot is indexed by the same radius and
  // advected azimuth, including the two folds beside the photon ring.
  let clumps = gas(radius,matter);
  let eddy = grain(matter*6.4+radius*2.7).x;
  let eddyScale = 1.+.8*(1.-arc);
  let knot = grain(matter*32.+radius*9.);
  let warp = radius + eddyScale*(.054*eddy+.014*knot.y+.015*clumps.z);
  let stripe = grain(vec2f(warp*10.8,matter.y*2.+matter.x*1.6));
  let fine = grain(vec2f(warp*24.3+.23*stripe.x,matter.x*6.+matter.y*3.));
  let specks = grain(matter*67.+radius*21.);
  let pattern = clumps.x*1.24+clumps.y*.54+clumps.z*.65+stripe.g*1.83+fine.z*1.34
    + knot.z*(1.44-.95*arc)+specks.y*(1.18-.53*arc);
  let streak = exp2(pattern);
  let edge = smoothstep(1.056,1.426,warp);
  let cutoff = 1.-smoothstep(3.49,5.36+1.57*front,radius);
  let distance = max(0.,warp-innerOrbit);
  let warmth = smoothstep(1.74,4.,radius);
  let tint = mix(vec3f(1.,.438,.098),vec3f(1.,.212,.042),warmth);
  let sideGain = mix(1.43,.78,right)*(1.-.24*bell(p.x*1.6));
  let body = 3.33*exp(-(1.01-.18*front)*distance)*sideGain;
  let rim = 1.17*bell((warp-2.62)*19.)+.74*bell((warp-1.98)*24.)
    +.46*bell((warp-3.68)*19.);
  let hot = 9.5*bell((warp-1.574)*21.)+.57*bell((warp-1.64)*9.);
  let tangent = bell(dir.y*2.6);
  let compression = 1.+(.22+1.45*tangent)*(1.-arc);
  var light = tint*(body*streak+rim)*compression;
  let ribbon = bell((warp-2.18)*10.4)+.47*bell((warp-3.08)*11.5);
  light += vec3f(1.85,1.02,.37)*ribbon*(.34+streak)*(.59+1.95*tangent);
  light += vec3f(1.,.67,.24)*hot*streak*sideGain;
  let contact = bell((radius-1.69)*1.58)*bell((side-1.34)*2.24);
  light += vec3f(18.,9.2,2.7)*contact*mix(1.,.15,right)*streak;
  light *= edge*cutoff*(1.-.56*front+.29*tangent);

  let beam = (1.-smoothstep(.88,1.53,side))*face*(1.-.5*right);
  let d = max(0.,radius-innerOrbit);
  let surface = smoothstep(1.07,1.25,warp);
  let turbulence = mix(.94,streak,smoothstep(.04,1.24,d));
  light += (vec3f(58.,16.,3.)*exp(-2.94*d)+vec3f(66.,52.,29.)*exp(-5.65*d))
    *beam*surface*turbulence;
  // Finite bright filaments travel with the gas. Their cooler margins
  // keep their course visible through the glare at either turn.
  let arms = vec2f(dot(matter,vec2f(-.651,.759)),dot(matter,vec2f(.711,-.703)));
  let knots = pow(max(arms,vec2f(0.)),vec2f(13.,21.));
  let run = vec2f(warp-2.19,warp-2.91);
  let edgeLine = dot(exp2(-run*run*116.),knots);
  let fire = dot(exp2(-run*run*630.),knots);
  light *= 1.-.52*edgeLine;
  light += vec3f(5.8,3.65,1.52)*fire*(.64+.65*streak);
  let diffuse = vec3f(.22,.06,.021)*exp(-1.06*max(0.,radius-2.67))*edge;
  light = (light+diffuse)*clear;
  let gap = max(0.,v);
  light += vec3f(.73,.38,.14)*exp(-gap*22.+min(0.,v)*7.)*(1.-smoothstep(1.,1.55,side));
  light += vec3f(.034,.016,.009)*exp(-gap*4.25+min(0.,v)*3.9);
  light += vec3f(.134,.042,.012)*bell((r-1.26)*7.2)*smoothstep(.07,.55,p.y);
  let exposure = smoothstep(1.42,2.59,side)*(.69+.3*right)+right*.18*smoothstep(.8,1.32,side);
  return light/(vec3f(1.)+light*exposure);
}

// Secondary image visible beneath the foreground, plus the narrow photon ring.
fn higherImages(p: vec2f, r: f32, open: f32, px: f32) -> vec3f {
  let x = p.x;
  let h = p.y;
  let v = h-surfaceHeight(x,open);
  let right = smoothstep(-.9,.9,x);
  let foot = bell(v*5.)*bell((r-1.22)*2.8);
  let face = smoothstep(-.046,.048,v);
  let b = max(0.,r-1.);
  let height = sqrt(h*h+.0006);
  let q = b / (1. + b*.06*max(0.,r/height-1.));
  let dir = normalize(vec2f(x*(.24+.12*open),-height));
  let edge = .133-.034*open;
  let radius = max(.6,innerOrbit+7.8*(q-edge));
  let disc = gas(radius,advect(dir,radius));
  let streak = exp2(disc.x*.85+disc.y*.96+grain(vec2f(q*88.,dir.x*1.3+cam.time*.27)).g*1.69);
  let gate = smoothstep(edge-.028,edge+.053,q)*(1.-smoothstep(.47,.68,q))
    *smoothstep(.062,.26,-h)*(1.-smoothstep(1.48,1.96,r));
  var light = vec3f(1.,.45,.102)*.55*exp(-7.8*(q-.175))*streak*gate;
  let rings = 1.24*bell((q-edge-.042)*176.)+.34*bell((q-edge-.1)*169.);
  light += vec3f(1.,.65,.29)*rings*streak*gate;
  // The upper image curls into the disk. Its dim lower counterpart stays
  // behind the foreground gas. Follow the bend with the reflected filaments.
  let branch = roundedMin(r-1.,v+.027,.164+.043*right);
  let dr = abs(branch);
  let turn = smoothstep(-.019,.025,v)*(1.-smoothstep(1.059,1.17,r));
  let width = max(.00335,.43*px) + foot*(.0011+.003*right);
  let halo = exp(-dr*46.)*.34 + exp(-dr*10.)*.019 + .29*bell(dr/.025);
  let core = 80.*bell(dr/width) + 1.2*bell(dr/.013);
  let lower = (r-1.) - (.05+.032*right)*bell((v+.042)*10.);
  let echoWidth = max(.00335,.43*px)+.002*foot;
  let echo = (1.-face)*(.037+7.3*bell((v+.043)*7.))
    * (bell(lower/echoWidth)+.075*bell(lower/.02));
  light += (vec3f(1.,.4,.082)*core + vec3f(1.,.32,.078)*halo)*turn + vec3f(1.,.4,.082)*echo;
  // Light from the outer limb wraps back under the rim. Use the same
  // distance for its eddies and its edge so they curve around the foot.
  let eddy = grain(vec2f(r*38.,v*21.+cam.time*.75));
  let bank = .16+.022*right-b+.038*bell(v*10.)+.022*eddy.x+.009*disc.z;
  let fold = roundedMin(roundedMin(r-1., bank, .068), v+.012+.022*eddy.y,.12);
  let stream = vec2f(fold*92.+.42*eddy.x,(v-.32*b)*7.+cam.time*.52);
  let reflection = grain(stream).y;
  let curls = grain(stream*vec2f(2.2,2.7)+.62*reflection).x;
  let amber = exp2(3.1*reflection+1.6*eddy.z+1.75*curls);
  let lace = smoothstep(-.05,.03,fold)*exp(-max(0.,fold)*9.);
  let glint = bell((bank+.007*curls)*92.) + .42*bell((fold+.005*reflection)*52.);
  let reflectionTint = vec3f(1.,.51,.18)*(.36+.72*amber);
  light += foot*(reflectionTint*(.21*lace+4.8*glint) + .43*amber*vec3f(1.,.52,.23)*lace);
  let rimHeat = bell((branch-.016)*34.)*bell(v*12.)*bell((r-1.03)*13.);
  light += vec3f(3.7,.67,.092)*rimHeat*amber;
  return light;
}

@fragment fn trace(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let aspect = cam.viewport.x/cam.viewport.y;
  let t = cam.approach;
  let open = clamp(t+cam.tilt,-.52,2.1);
  let wide = smoothstep(.62,1.6,aspect);
  let aim = mix(vec2f(.5), vec2f(.56+.0026*t,.5393-.010*t), wide);
  let scale = min(cam.viewport.y, cam.viewport.x*1.025)*(.26+.028*t)*cam.zoom;
  let local = (pos.xy - aim*cam.viewport)*vec2f(1.,-1.)/scale;
  let p = vec2f(dot(local,cam.roll),dot(local,vec2f(-cam.roll.y,cam.roll.x)));
  let r = max(.0001,length(p));
  let bg = sky(p,r,1./scale);
  let shadow = vec3f(.0073,.0036,.0048);
  let glow = higherImages(p,r,open,1./scale);
  let cloud = primaryDisk(p,r,open);
  let skyMask = smoothstep(1.19,1.72,r) * smoothstep(.17,.55,abs(p.y));
  let space = mix(shadow,bg,skyMask) / (1. + 24.*(cloud.g+glow.g));
  let rgb = space + glow + cloud*vec3f(1.,.92,.76);
  return vec4f(rgb,1.);
}
