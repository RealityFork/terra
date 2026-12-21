// Distances in the image plane are measured in photon-ring radii.
// Closed-form lens approximation for a nearly edge-on Keplerian disk.
// The direct and bent rays sample the same orbiting gas at different depths.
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
fn gas(radial: f32, direction: vec2f, orbit: f32, stretch: f32, speed: f32) -> vec3f {
  let speedAtR = speed * inverseSqrt(orbit * orbit * orbit);
  let baseSpeed = speed * .42;
  let age = 8.0 * sin((cam.time-6.)*.125) + 6.;
  let d = spin(direction, -cam.time*baseSpeed - age*(speedAtR-baseSpeed));
  let v = radial * stretch;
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

fn lens(p: vec2f, r: f32, open: f32, px: f32) -> vec3f {
  let x = p.x;
  let h = p.y;
  let v = h-surfaceHeight(x,open);
  let below = 1.0 - smoothstep(-.09,.025,v);
  let right = smoothstep(-.9,.9,x);
  let foot = bell(v*5.)*bell((r-1.22)*2.8);
  let slope = mix(max(.018, .066 + open*.14), .06, below);
  // Approximate the disc intersection of rays which bend around the far side.
  // At grazing angles a circular orbit opens into the flattened outer disk.
  let height = sqrt(h*h+.0006);
  let grazing = sqrt(v*v+.0064);
  let b = max(0.,r-1.);
  let bend = max(0.,r/mix(height,grazing,foot)-1.);
  let coord = b / (1. + b*slope*bend) - .012*smoothstep(.03,.25,h)*bell((r-1.32)*3.)
    - (.007+.012*right)*foot;
  let q = coord + .006*grain(vec2f(p.x*4.,coord*14.)).r*bell(height*2.7);
  let dir = normalize(vec2f(x*(.24+.12*open),height));
  let disc = gas(q,dir,1.4+q*3.,60.,.52);
  let fall = (1. - smoothstep(.06,.27,height)) * smoothstep(1.4,1.91,r);
  let edge = mix(.146+.015*open,.133-.034*open,below);
  let bright = edge + .047-.008*open + .005*disc.z;
  let inner = smoothstep(edge-.028,edge+.053,q);
  let outer = 1.-smoothstep(.48,.69,q);
  let arc = grain(vec2f(coord*88.,dir.x*1.3+cam.time*.27));
  let lines = grain(vec2f(coord*172.,dir.x*1.8+cam.time*.43));
  let streak = exp2(disc.x*.85 + disc.y*.96 + disc.z*.26 + arc.g*1.69 + lines.r*1.28);
  let band = 2.96*exp(-7.8*(q-.175))*inner*outer;
  let caustic = (6.*bell((q-bright)*183.) + .33*bell((q-bright-.009)*72.))*streak
     * max(smoothstep(.08,.35,height), .48*foot);
  let rim = (.1*bell((q-.2)*8.) + .78*bell((q-.33)*225.)
    + .4*bell((q-.46)*220.) + .7*bell((q-.244)*240.))*inner;
  let tint = mix(vec3f(1.,.472,.113), vec3f(1.,.235,.046),smoothstep(.24,.57,q));
  let lensFade = (1.-.84*below)*(1.-.92*fall)*(1.-.28*x/max(r,1.))
    * (1.-.24*bell(p.x*1.6));
  var light = tint * ((band*streak+rim)*lensFade);
  light += vec3f(1.,.71,.31)*caustic*lensFade;
  let face = smoothstep(-.046,.048,v);
  light *= max(foot*face*3.1,mix(smoothstep(.03,.125,height), smoothstep(.08,.27,height),smoothstep(1.3,2.1,r)));
  let upperLimb = smoothstep(.02,.31,h);
  light *= (1.-.975*smoothstep(1.48,2.03+.34*upperLimb,r))
    * (1.+upperLimb*bell((r-1.53)*3.2)*.56);
  light += vec3f(.012,.006,.003)*bell((q-edge-.14)*2.85)*smoothstep(.0,.11,b)*(1.-smoothstep(1.48,1.98,r));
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
  let echo = (1.-face)*(.072+6.2*bell((v+.043)*10.))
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

fn direct(p: vec2f, open: f32) -> vec3f {
  let x = p.x;
  let h = p.y;
  let side = abs(x);
  let channel = bell((side-1.115)*10.);
  let innerHeight = surfaceHeight(x,open) - (.018+.008*open)*channel;
  let depth = (innerHeight-h)/(1.+.42*open);
  let z = max(.03, 1.+depth*6.8);
  let plane = vec2f(x,-z);
  let orbit = length(plane);
  let dir = plane/orbit;
  let profile = gas(depth + .011*x*x,dir,1.+.18*orbit,14.,.54);
  let stream = vec2f((x-.68*cam.time)*4.7,(depth+.012*x*x)*29.);
  let knots = grain(stream*.78).x*.83 + grain(stream*2.2).y + grain(stream*4.3).z*.7;
  let s = max(depth,0.);
  let flecks = grain(stream*vec2f(6.7,4.2) + 1.4*profile.x).w;
  let turbulenceGain = exp2(.57*profile.x+.61*profile.y+.66*profile.z+.94*knots+.65*flecks);
  let right = smoothstep(.1,2.1,x);
  let beam = (48.*exp(-15.8*s)+10.8*exp(-7.9*s)+.52*exp(-2.93*s))
     * mix(.88, turbulenceGain,smoothstep(.0,.13,s));
  let softness = .025+.003*profile.z+.009*smoothstep(.72,1.02,side);
  let above = max(-depth,0.);
  let surface = smoothstep(-softness,.014, depth+.003*profile.x+.0018*flecks);
  let v = h-innerHeight;
  var front = vec3f(1.,.272,.056) * beam;
  front += vec3f(61.,47.,26.)*exp(-25.5*s)*mix(.9,turbulenceGain,smoothstep(.02,.16,s));
  front *= surface * (1.-smoothstep(.85,1.44,side)) *
    (1.-.86*bell((side-1.11)*8.)*smoothstep(-.04,.018,v));
  front += vec3f(.41,.21,.068)*exp(-above*28.)*exp(-s*9.);
  front += vec3f(.78,.48,.175)*bell(depth/.031)*(1.-smoothstep(.88,1.34,side));
  front += vec3f(.022,.012,.007)*exp(-above*5.)*exp(-s*6.);
  // See the outer annulus in perspective where the rays miss the shadow.
  let flatten = .067+.065*open;
  let lift = (.115+.064*open)*bell((side-1.18)*2.32)*smoothstep(-.14,.28,h);
  let sideZ = (h + .087 + .014*open - lift)/flatten;
  let disk = vec2f(x, sideZ);
  let fixedDir = disk/max(.001,length(disk));
  // One projected orbit sweeps down the far image, turns at the sky
  // plane, and returns along the underside of the foreground sheet.
  let dx = max(0.,side-1.135);
  let planeDist = v-.006+.014*right;
  let projected = side + (80.*dx/(1.+3.*dx))*planeDist*planeDist;
  let sweep = (1.-smoothstep(1.61,2.52,side))*smoothstep(-.37,-.08,v);
  let diskR = max(.001,mix(length(disk),projected,sweep));
  let rings = gas(diskR,fixedDir,1.1+diskR*.36,6.6,.68);
  let lag = inverseSqrt(max(diskR,1.))-.68;
  let matter = spin(fixedDir,-.41*cam.time - lag*4.8*sin((cam.time-6.)*.127));
  let ridges = diskR*8.3 + .58*grain(matter*7.+diskR*4.).x + .38*grain(matter*31.+diskR*12.).y;
  let stripes = grain(vec2f(ridges, matter.y*4. + matter.x*2.));
  let lace = grain(vec2f(ridges*2.3, matter.x*8.+matter.y*4.));
  let spiral = rings.x*1.56 + rings.y*.3 + rings.z*.59 + stripes.y*3.2 + lace.z*1.68
    + .64*cos(17.*diskR+matter.x*3.);
  let plasma = exp2(spiral) * (1.-smoothstep(3.12,4.3,diskR));
  let outer = exp(-max(diskR-1.5,0.)*1.38) * (plasma+.092);
  let flare = bell((h+.04)*10.5)*bell((x+1.19)*3.65)
     * smoothstep(.906,1.17,side) * (1.-smoothstep(.0,.18,h));
  let rolloff = smoothstep(1.1,2.63,side);
  let folded = side - .70*max(0.,h-.03) + .021*rings.z;
  let edge = smoothstep(.932,1.25,folded) * smoothstep(-.74,-.12,h)
    * smoothstep(.92,1.18,diskR);
  let sideHeat = exp(-max(0.,-h-.2)*3.55) * exp(-max(0.,h)*15.)
    * smoothstep(.87,1.4,folded) * turbulenceGain;
  let veins = 1. + .48*grain(vec2f(matter.x*40.+ridges*2.,ridges*3.1)).x + .63*rings.x;
  let back = vec3f(6.7,3.46,.92)*outer*edge*max(.18,veins)
     + vec3f(.85,.207,.04)*sideHeat;
  let veil = exp(-abs(h+.108)*4.3) * smoothstep(.87,1.65,folded) * (1.-smoothstep(2.33,4.,side));
  front *= mix(1., .15, rolloff) * (1.-.58*right);
  let hot = vec3f(12.,9.,6.)*flare*(.77+.3*plasma);
  // The back sheet appears only beyond the bend. Its contours must not
  // run horizontally across the dark channel between the two images.
  let horizon = side - (1.212+.047*right) - .63*max(v,0.) + .031*rings.z;
  let clearance = -roundedMin(-horizon,v,.156);
  let feather = smoothstep(.053,.32,v);
  let visible = smoothstep(-.044-.111*feather,.071+.32*feather,clearance);
  let contact = bell((side-1.34)*3.02)*bell(v*6.7);
  let scatter = vec3f(23.,10.,2.8)*contact*exp2(1.2*rings.z+.68*knots)*(1.-.9*right);
  let haze = vec3f(.18,.046,.014)*bell((side-1.76)*2.1)*bell((v-.09)*4.7);
  let sheet = back + hot + scatter + haze + vec3f(.35,.099,.015)*veil;
  let emission = front + sheet*visible*mix(vec3f(1.),vec3f(1.,.74,.61),feather);
  // A gradual exposure change across the torus keeps the receding limb amber.
  let exposure = 1. + smoothstep(1.21,2.08,side)*(.81+.47*right) + right*.21*smoothstep(.86,1.17,side);
  return emission/(vec3f(1.)+emission*(exposure-1.));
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
  let glow = lens(p,r,open,1./scale);
  let cloud = direct(p,open);
  let skyMask = smoothstep(1.19,1.72,r) * smoothstep(.17,.55,abs(p.y));
  let space = mix(shadow,bg,skyMask) / (1. + 24.*(cloud.g+glow.g));
  let rgb = space + glow + cloud*vec3f(1.,.92,.76);
  return vec4f(rgb,1.);
}
