// Bake four channels of density inputs once. A periodic lattice lets the
// wind advect the volume across cell boundaries without a visible seam.
@group(0) @binding(1) var weather: texture_3d<f32>;
@group(0) @binding(2) var linearRepeat: sampler;
@group(0) @binding(3) var atlas: texture_storage_3d<rgba8unorm,write>;

fn periodic(uv: vec3<f32>, cells: f32, phase: f32) -> f32 {
  let pos = uv*cells + phase;
  let a = floor(pos);
  let b = a+1.;
  let lo = a - cells*floor(a/cells);
  let hi = b - cells*floor(b/cells);
  let f = fract(pos);
  let w = f*f*(3.-2.*f);
  return mix(
    mix(mix(hash(lo),hash(vec3<f32>(hi.x,lo.yz)),w.x),
        mix(hash(vec3<f32>(lo.x,hi.y,lo.z)),hash(vec3<f32>(hi.xy,lo.z)),w.x),w.y),
    mix(mix(hash(vec3<f32>(lo.xy,hi.z)),hash(vec3<f32>(hi.x,lo.y,hi.z)),w.x),
        mix(hash(vec3<f32>(lo.x,hi.yz)),hash(hi),w.x),w.y),w.z);
}

@compute @workgroup_size(4,4,4)
fn bakeClouds(@builtin(global_invocation_id) id: vec3<u32>) {
  let uv = (vec3<f32>(id)+.5)/vec3<f32>(textureDimensions(atlas));
  let base = periodic(uv,16.,0.);
  let detail = .55*base+.26*periodic(uv,32.,2.34)+.14*periodic(uv,64.,7.64)+.05*periodic(uv,112.,5.17);
  let billow = periodic(uv,18.,0.);
  let map = vec3<f32>(uv.x,0.,uv.z);
  let height = periodic(map+vec3<f32>(0,.4,0),5.,0.);
  let opening = periodic(map+vec3<f32>(0,.186,0),7.,1.24);
  textureStore(atlas,vec3<i32>(id),vec4<f32>(detail,billow,height,opening));
}

// The first ridge crosses the outbound path. Beyond it two high cloud
// banks frame a clear passage, with a much lower layer visible underneath.
fn density(p: vec3<f32>) -> f32 {
  let q = p + vec3<f32>(view.eyeTime.w*1.7,0,view.eyeTime.w*.53);
  let field = textureSampleLevel(weather,linearRepeat,q*.001,0.);
  let coarse = field.b;
  let corridor = 18.0 + 34.0*sin((q.z-230.0)*.0054);
  let offset = abs(p.x-corridor);
  let towers = smoothstep(44.,141.,offset)*smoothstep(8.,180.,p.z)*(1.-smoothstep(510.,740.,p.z));
  let ridge = 1.-smoothstep(0.,74.,abs(q.z-92.0));
  let billow = field.g;
  let height = 22. + 126.*smoothstep(.26,.86,coarse) + towers*160.;
  let trough = (1.-smoothstep(28.,100.,offset))*(1.-smoothstep(350.,560.,p.z));
  let top = mix(height,27.+billow*55.,trough) + (billow-.5)*53.;
  let cap = max(top, ridge*147.+(billow-.45)*32.);
  if (p.y > cap+18.) { return 0.; }
  let shape = smoothstep(-160.,-85.,p.y)*(1.-smoothstep(cap-32.,cap+14.,p.y));
  let vapor = field.r + (coarse-.50)*.29 + .082*towers + .125*ridge;
  let coverage = smoothstep(.19,.57,field.a+.65*max(ridge,towers));
  return smoothstep(.402,.747,vapor)*shape*coverage*.105;
}

fn atmosphere(d: vec3<f32>, sunDirection: vec3<f32>) -> vec3<f32> {
  let sky = mix(view.b.rgb,view.a.rgb,pow(clamp(d.y+.02,0.,1.),.43));
  let below = sky*mix(vec3<f32>(.14,.28,.53),vec3<f32>(1),smoothstep(-.47,.012,d.y));
  let alignment = max(0.,dot(sunDirection,d));
  let halo = view.c.rgb*(.12*pow(alignment,8.)+.52*pow(alignment,105.)+14.*smoothstep(.99951,.99968,alignment));
  return max(below+halo,vec3<f32>(0));
}

fn triangleHit(o: vec3<f32>, d: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
  let ab = b-a;
  let ac = c-a;
  let p = cross(d,ac);
  let determinant = dot(ab,p);
  if (abs(determinant) < .00001) { return -1.0; }
  let s = o-a;
  let u = dot(s,p)/determinant;
  let q = cross(s,ab);
  let v = dot(d,q)/determinant;
  if (u < 0.0 || v < 0.0 || u+v > 1.0) { return -1.0; }
  return dot(ac,q)/determinant;
}

struct Craft {
  distance: f32,
  color: vec3<f32>,
}

// Analytic hull, cockpit and tapered lifting surfaces in glider space.
fn hull(o: vec3<f32>, d: vec3<f32>, radii: vec3<f32>) -> f32 {
  let a = o/radii;
  let b = d/radii;
  let h = dot(a,b);
  let disc = h*h-dot(b,b)*(dot(a,a)-1.);
  if (disc < 0.) { return -1.; }
  return (-h-sqrt(disc))/dot(b,b);
}

fn glider(d: vec3<f32>, sun: vec3<f32>) -> Craft {
  let center = vec3<f32>(0,-5.0+sin(view.eyeTime.w*1.68)*.072,10.5);
  let bank = view.light.w;
  let unroll = mat2x2<f32>(cos(bank),-sin(bank),sin(bank),cos(bank));
  let o = vec3<f32>(unroll*(-center.xy),-center.z);
  let v = vec3<f32>(unroll*d.xy,d.z);
  let sunLocal = vec3<f32>(unroll*sun.xy,sun.z);
  let ivory = vec3<f32>(1.32,1.22,1.02);
  let red = vec3<f32>(1.38,.043,.012);
  let blue = vec3<f32>(.012,.042,.084);
  var hit = Craft(1e5,vec3<f32>(0));
  let k = min(1.,view.rightAspect.w*.83);
  let span = 5.18*k;
  let lightAtWing = exp(-24.*density(view.eyeTime.xyz+center+sun*15.));
  let localSun = lightAtWing*(.26+.74*smoothstep(.03,.29,sunLocal.y+.08));
  for (var side = 0u; side < 2u; side++) {
    let sign = select(-1.,1.,side==1u);
    let front = vec3<f32>(0.,0.,1.02);
    let root = vec3<f32>(0.,0.,-.48);
    let lead = vec3<f32>(sign*span,.42,.15);
    let tip = vec3<f32>(sign*span,.42,-.30);
    let a = triangleHit(o,v,front,root,lead);
    let b = triangleHit(o,v,lead,root,tip);
    let t = max(a,b);
    if (t > 0. && t < hit.distance) {
      let p = o+v*t;
      let u = abs(p.x)/span;
      let chord = (1.02-.87*u-p.z)/(1.50-1.05*u);
      let accent = u>.835 || (u>.757 && u<.784);
      let seam = abs(chord-.75)<.012 && u>.34;
      let shade = (.68+.28*cos((chord-.42)*3.14))*(.64+.47*localSun);
      let glint = pow(max(0.,1.-abs(u-.48-.42*sunLocal.x*sign)),18.) * (.42+localSun);
      let falloff = .64+.36*smoothstep(.02,.22,u);
      let paint = mix(ivory,red,select(0.,1.,accent))*shade*select(1.,.36,seam)*falloff;
      hit = Craft(t,paint*mix(vec3<f32>(.34,.49,.79),vec3<f32>(1.,.94,.83),lightAtWing)
        + view.c.rgb*lightAtWing*(glint*.61+smoothstep(.83,1.,chord)*.48));
    }
    let winglet = triangleHit(o,v,tip,lead,tip+vec3<f32>(sign*.13,.43,-.1));
    if (winglet > 0. && winglet < hit.distance) { hit = Craft(winglet,red*1.4); }
    let tail = triangleHit(o,v,vec3<f32>(0,.26,-1.58),vec3<f32>(0,.25,-2.32),vec3<f32>(sign*1.32*k,.24,-2.2));
    if (tail > 0. && tail < hit.distance) { hit = Craft(tail,ivory*.9); }
  }
  let fin = triangleHit(o,v,vec3<f32>(0,0,-1.06),vec3<f32>(.065,.76,-2.19),vec3<f32>(0,-.08,-2.28));
  if (fin > 0. && fin < hit.distance) { hit = Craft(fin,red); }
  let shell = vec3<f32>(.214,.22,2.18);
  let fuselage = hull(o,v,shell);
  if (fuselage > 0. && fuselage < hit.distance) {
    let p = o+v*fuselage;
    let n = normalize(p/(shell*shell));
    let diffuse = max(dot(n,sunLocal),0.);
    hit = Craft(fuselage,mix(ivory,red,select(0.,1.,p.z < -1.5))*(.38+.78*diffuse));
  }
  let cockpit = vec3<f32>(0,.157,.9);
  let glass = vec3<f32>(.17,.184,.68);
  let t = hull(o-cockpit,v,glass);
  if (t > 0. && t < hit.distance) {
    let n = normalize((o-cockpit+v*t)/(glass*glass));
    hit = Craft(t,blue+view.c.rgb*.38*smoothstep(.1,.94,reflect(v,n).y));
  }
  return hit;
}

@fragment fn sceneColor(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
  let eye = view.eyeTime.xyz;
  let d = rayDirection(pixel.xy);
  let sunDirection = normalize(view.light.xyz);
  let craft = glider(d,sunDirection);
  let sky = atmosphere(d,sunDirection);
  let farLimit = min(craft.distance,1370.0);
  let iy = 1.0/select(d.y,0.0001,abs(d.y)<0.0001);
  let slab = vec2<f32>((-160.0-eye.y)*iy,(364.0-eye.y)*iy);
  let first = max(0.0,min(slab.x,slab.y));
  let last = min(farLimit,max(slab.x,slab.y));
  var transmission = 1.0;
  var cloud = vec3<f32>(0);
  if (last > first) {
    let random = .275 + .45*hash(vec3<f32>(floor(pixel.xy),32.7));
    let interval = last-first;
    const steps = 56u;
    for (var i = 0u; i < steps; i++) {
      let f = (f32(i)+random)/f32(steps);
      let along = first+interval*(.105*f+.895*f*f);
      let stepLength = interval*(.105+1.79*f)/f32(steps);
      let p = eye+d*along;
      let base = density(p);
      if (base < .0002) { continue; }
      // Fine erosion needs only the primary sample. Keep the two shadow taps coarse.
      let wisps = textureSampleLevel(weather,linearRepeat,p*.004+vec3<f32>(.006,0.,.002)*view.eyeTime.w,0.).r;
      let vapor = base*smoothstep(.22,.62,wisps);
      if (vapor > .0002) {
        let nearSun = density(p+sunDirection*13.0);
        let shadow = nearSun*20.0+density(p+sunDirection*42.0)*46.0;
        let rim = smoothstep(.005,.033,base-nearSun)*.27;
        let light = mix(vec3<f32>(.044,.092,.225),vec3<f32>(1.84,1.95,2.18),exp(-shadow*1.47)+rim);
        let horizon = 1.0-exp(-along*.00072);
        let glow = view.c.rgb*(.22*pow(max(dot(d,sunDirection),0.0),12.0))*exp(-shadow*.46);
        let day = select(1.0,.42,view.b.w==2.0);
        let shade = exp(-shadow*1.12);
        let lit = mix(vec3<f32>(.032,.078,.19),light*view.c.rgb*vec3<f32>(.71,.56,.47),shade+rim)*day + glow;
        let volumeColor = mix(lit,sky,horizon*.53);
        let alpha = 1.0-exp(-vapor*stepLength);
        cloud += transmission*alpha*volumeColor;
        transmission *= 1.0-alpha;
        if (transmission < .014) { break; }
      }
    }
  }
  let behind = select(sky,craft.color,craft.distance < 1e4);
  var color = cloud+transmission*behind;
  let start = u32(view.a.w);
  if (d.z > .02) {
    for (var i = 0u; i < 2u; i++) {
      let id = f32(start+i);
      let t = ((id+1.0)*230.0-eye.z)/d.z;
      if (t <= .0 || t >= craft.distance) { continue; }
      let center = vec2<f32>(18.0+sin(id*1.27)*45.0,109.0+cos(id*.92)*18.0);
      let p = eye.xy+d.xy*t-center;
      let rim = abs(length(p)-22.0);
      let pulse = .63+.37*smoothstep(.18,.54,abs(fract(atan2(p.y,p.x)*2.54648)-.5)*2.0);
      let stroke = max(.14,t/view.upHeight.w);
      let ring = 1.0-smoothstep(stroke*.3,stroke*1.5,rim);
      let halo = exp(-rim*.78)*.22;
      let brightness = (ring*pulse+halo)*exp(-t*.0010)*(.11+.89*transmission)*select(1.,.35,i==1u);
      color += brightness*vec3<f32>(2.0,1.46,.72);
    }
  }
  let uv = screen(pixel.xy)/vec2<f32>(view.rightAspect.w,1);
  return vec4<f32>(color*(1.-.17*dot(uv,uv)),1);
}
