struct Frame {
  clip: mat4x4f,
  inverseClip: mat4x4f,
  mirror: mat4x4f,
  eyeTime: vec4f,
  sea: vec4f,
  hull: vec4f,
  sun: vec4f,
};
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var fields: texture_2d_array<f32>;
@group(0) @binding(2) var fieldSampler: sampler;
@group(0) @binding(3) var mirrorMap: texture_2d<f32>;
@group(0) @binding(4) var mirrorSampler: sampler;

fn hash21(p: vec2f) -> f32 {
  var p3=fract(vec3f(p.x,p.y,p.x)*.1031);
  p3+=dot(p3,p3.yzx+33.33);
  return fract((p3.x+p3.y)*p3.z);
}
fn noise2(p: vec2f) -> f32 {
  let i=floor(p); let f=fract(p);
  let u=f*f*(3-2*f);
  return mix(mix(hash21(i),hash21(i+vec2f(1,0)),u.x),
    mix(hash21(i+vec2f(0,1)),hash21(i+vec2f(1,1)),u.x),u.y);
}
fn fbm(p: vec2f) -> f32 {
  var coord=p; var total=0.0; var weight=.51;
  for(var i=0;i<5;i++){
    total+=noise2(coord)*weight;
    coord=mat2x2f(1.64,-1.27,1.27,1.64)*coord+vec2f(12.2,4.1);
    weight*=.49;
  }
  return total;
}
fn sunDot(d: vec3f) -> f32 { return max(dot(d,frame.sun.xyz),0); }
fn atmosphere(d: vec3f) -> vec3f {
  let s=sunDot(d);
  let zenith=vec3f(.036,.075,.129);
  let horizon=mix(vec3f(.114,.164,.225),vec3f(.54,.281,.126),pow(s,11));
  let air=mix(zenith,horizon,exp(-max(d.y,0)*5.4));
  return air+vec3f(.89,.31,.085)*(.12*pow(s,16)+.53*pow(s,104));
}
fn cloudCoordinates(d: vec3f) -> vec2f {
  return d.xz/(max(d.y,0)+.15)*vec2f(2.15,2.85)+vec2f(7.6,-3);
}
fn clouds(d: vec3f, base: vec3f) -> vec3f {
  let s=sunDot(d);
  let sheet=cloudCoordinates(d);
  let broad=fbm(sheet*.51);
  let warped=sheet+.8*vec2f(broad,noise2(sheet*.59+4.6));
  let detail=fbm(warped);
  let density=mix(detail,broad,.31);
  let gap=.09*pow(s,95)+.07*pow(s,370);
  let cover=smoothstep(.31+gap,.59+gap,density);
  let edge=fbm(warped+vec2f(-.28,-.51));
  let lit=smoothstep(-.08,.1,detail-edge);
  let warm=pow(s,15);
  let shadow=mix(vec3f(.020,.034,.055),vec3f(.062,.040,.037),warm);
  let lining=mix(vec3f(.108,.165,.231),vec3f(.95,.41,.116),warm);
  let layer=mix(shadow,lining,lit*(1-.66*cover));
  let heightFade=smoothstep(-.004,.055,d.y);
  let veil=smoothstep(.51,.71,fbm(sheet*vec2f(1.7,3.5)+vec2f(31,9)));
  let veilColor=mix(vec3f(.114,.139,.174),vec3f(.69,.294,.1),warm);
  return mix(mix(base,veilColor,veil*.49*heightFade),layer,cover*heightFade*.97);
}
struct SkyPixel { @builtin(position) clip: vec4f, @location(0) ndc: vec2f };
@vertex fn skyVertex(@builtin(vertex_index) i: u32) -> SkyPixel {
  let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3))[i];
  return SkyPixel(vec4f(p,1,1),p);
}
@fragment fn skyColor(pixel: SkyPixel) -> @location(0) vec4f {
  let world=frame.inverseClip*vec4f(pixel.ndc,.997,1);
  var d=normalize(world.xyz / world.w - frame.eyeTime.xyz);
  if(frame.sun.w<0) { d.y=abs(d.y); }
  let a=atmosphere(d)+vec3f(9.5,5.9,2.7)*smoothstep(.99982,.99989,sunDot(d));
  return vec4f(clouds(d,a),1);
}

fn field(p: vec2f, band: i32) -> vec4f {
  return textureSampleLevel(fields,fieldSampler,p+vec2f(.5/64),band,0);
}
struct Surface { offset: vec3f, dx: vec3f, dz: vec3f, foam: f32 };
fn cascade(surface: Surface, p: vec2f, band: i32, tile: f32, spacing: f32, weight: f32) -> Surface {
  if(weight < .001){return surface;}
  let uv=p/tile;
  let stepSize=max(.55,.45*spacing);
  let t=stepSize/tile;
  let center=field(uv,band);
  let dx=(field(uv+vec2f(t,0),band).xyz-field(uv-vec2f(t,0),band).xyz)*(weight/(2*stepSize));
  let dz=(field(uv+vec2f(0,t),band).xyz-field(uv-vec2f(0,t),band).xyz)*(weight/(2*stepSize));
  return Surface(surface.offset+center.xyz*weight,surface.dx+dx,surface.dz+dz,max(surface.foam,center.a*weight));
}
struct WaterPixel {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
  @location(1) normal: vec3f,
  @location(2) compression: f32,
  @location(3) foam: f32,
  @location(4) reflected: vec4f,
  @location(5) waterParcel: vec2f,
};
@vertex fn waterVertex(@location(0) grid: vec3f) -> WaterPixel {
  let xz=grid.xy+frame.sea.yz;
  let spacing=grid.z;
  let fade=1-smoothstep(260,1050,distance(xz,frame.eyeTime.xz));
  // Preserve the hull probes' coordinates locally. Offshore, bend the sampling
  // domain over long distances so neighboring spectral tiles fall out of phase.
  let offshore=smoothstep(24,85,length(xz-vec2f(0,frame.sea.w)));
  let coastUv=xz*.012;
  let driftOffset=vec2f(noise2(coastUv+vec2f(7,31)),noise2(coastUv*.79-13))-.5;
  let offshoreParcel=xz+offshore*21.0*driftOffset;
  var state=Surface(vec3f(0),vec3f(1,0,0),vec3f(0,0,1),0);
  state=cascade(state,offshoreParcel,0,263,spacing,fade*(1-smoothstep(7,14,spacing)));
  state=cascade(state,offshoreParcel,1,79,spacing,fade*(1-smoothstep(1.6,4.6,spacing)));
  state=cascade(state,offshoreParcel,2,23,spacing,fade*(1-smoothstep(.58,1.6,spacing)));
  let world=vec3f(xz.x,0,xz.y)+state.offset;
  let n=cross(state.dz,state.dx);
  let reflection=frame.mirror*vec4f(world.x,0,world.z,1);
  return WaterPixel(frame.clip*vec4f(world,1),world,normalize(vec3f(n.x,max(n.y,.045),n.z)),1-n.y,state.foam,reflection,offshoreParcel);
}
fn noiseSlope(p: vec2f) -> vec2f {
  let i=floor(p); let f=fract(p);
  let u=f*f*(3-2*f); let du=6*f*(1-f);
  let a=hash21(i); let b=hash21(i+vec2f(1,0)); let c=hash21(i+vec2f(0,1)); let d=hash21(i+vec2f(1,1));
  return du*vec2f(mix(b-a,d-c,u.y),mix(c-a,d-b,u.x));
}
fn capillary(p: vec2f, wind: vec2f, scale: vec2f, speed: f32, footprint: f32) -> vec2f {
  let side=vec2f(-wind.y,wind.x);
  let q=vec2f(dot(p,wind),dot(p,side))*scale;
  let slope=noiseSlope(q-vec2f(frame.eyeTime.w*speed,0))*normalize(scale);
  return (wind*slope.x+side*slope.y)*(1-smoothstep(.18,1.08,footprint*max(scale.x,scale.y)));
}
// Recover sub-metre slopes per pixel, below the resolution of the ocean mesh.
fn shortWaveNormal(parcel: vec2f, footprint: f32) -> vec3f {
  let stepMetres=max(9.7/64.0,min(footprint,.48));
  let uv=parcel/9.7;
  let delta=vec2f(stepMetres/9.7,0);
  let tx=vec3f(2*stepMetres,0,0)+field(uv+delta,3).xyz-field(uv-delta,3).xyz;
  let tz=vec3f(0,0,2*stepMetres)+field(uv+delta.yx,3).xyz-field(uv-delta.yx,3).xyz;
  return normalize(cross(tz,tx));
}
fn wake(q: vec2f) -> f32 {
  let aft=-q.y-14.4;
  let len=max(aft,0);
  let drift=q.y+frame.eyeTime.w*frame.hull.w*.88;
  let jitter=noise2(vec2f(q.x*.55,drift*.39))-.5;
  let spread=2.35+.332*len;
  let armDist=(abs(q.x)-spread-jitter*(.7+.021*len))/(.48+.025*len);
  let inside=1-smoothstep(.72,1,abs(q.x)/max(spread,.01));
  let eddies=noise2(vec2f(q.x*.31,drift*.21)+2.7*jitter);
  let churn=exp(-abs(q.x)/(1.16+.035*len))*exp(-len*.036);
  let turbulence=.56*noise2(vec2f(q.x*1.03,drift*.78))+.44*noise2(vec2f(q.x*2.17,drift*1.95)+12);
  return smoothstep(-2.8,2.1,aft)*exp(-len*.021)*(.62*exp(-armDist*armDist)+.53*churn+.23*smoothstep(.4,.83,eddies)*inside)*smoothstep(.23,.75,turbulence);
}

fn hullWash(q: vec2f,height: f32) -> f32 {
  let local=clamp(height-frame.hull.x+q.y*frame.hull.y-q.x*frame.hull.z,-2.4,2.4);
  let bow=smoothstep(-2.5,3.5,q.y);
  let z=q.y-local*mix(-.16,.62,bow);
  let u=clamp(abs(z+1.10)/mix(15.7,16.45,bow),0,1);
  let beam=max(0,3.97*pow(max(0,1-pow(u,3.45)),mix(.67,.88,bow))+local*.38*(1-smoothstep(.85,1,u)));
  let edge=abs(q.x)-beam;
  let f=smoothstep(3,14.9,z);
  let line=smoothstep(-17.2,-14.6,z)*(1-smoothstep(15.1,16.4,z));
  let crawl=noise2(vec2f(q.x*1.14,z*.75+frame.eyeTime.w*2.92));
  let bursts=noise2(vec2f(q.x*2.15,z*1.86+frame.eyeTime.w*5.3)+8);
  let a=(edge-.26-.49*f)/(.5+.68*f);
  let b=(edge-1.22-.42*f)/(.84+.5*f);
  let wash=line*(.52+.57*f)*exp(-a*a)*(.35+.65*crawl);
  let spit=line*f*exp(-b*b)*smoothstep(.36,.8,.56*bursts+.44*crawl);
  return clamp(wash+.47*spit,0,1);
}
fn displayToLinear(color: vec3f) -> vec3f {
  // Terra's reflection target is display sRGB with Reinhard and 1.16 exposure.
  let l=select(color/12.92,pow((color+.055)/1.055,vec3f(2.4)),color>vec3f(.04045));
  return l/(max(vec3f(.09),1-l)*1.16);
}
@fragment fn waterColor(input: WaterPixel) -> @location(0) vec4f {
  let p=input.world.xz;
  let relative=p-vec2f(0,frame.sea.w);
  let view=normalize(frame.eyeTime.xyz-input.world);
  let dist=distance(frame.eyeTime.xyz,input.world);
  let footprint=length(fwidth(p));
  let drift=p-vec2f(-.27,.63)*frame.eyeTime.w;
  let warp=vec2f(noise2(drift*.16+11),noise2(drift*.20-18))-.5;
  let q=p+5.6*warp;
  let exposure=dot(input.normal.xz,vec2f(-.49,.872));
  let gust=noise2(drift*.044+warp*.4);
  let windPatch=mix(.36,1.19,smoothstep(.18,.82,gust+.48*exposure));
  // The 9.7 m short-wave tile otherwise repeats many times in one view.
  // Deform its phase continuously in world space before projecting it to pixels.
  let rippleParcel=input.waterParcel+vec2f(
    noise2(input.waterParcel*.092+vec2f(13,7)),
    noise2(input.waterParcel*.074+vec2f(-4,29)))*4.7;
  let rippleFootprint=max(length(dpdx(rippleParcel)),length(dpdy(rippleParcel)));
  let rippleN=shortWaveNormal(rippleParcel,rippleFootprint);
  let detailFade=(1-smoothstep(.13,.62,rippleFootprint))*(.64+.16*gust);
  let micro=.072*capillary(q,vec2f(-.49,.872),vec2f(2.4,.84),2.26,footprint)*windPatch;
  let slope=rippleN.xz/max(.38,rippleN.y)*detailFade+micro;
  let n=normalize(input.normal+vec3f(slope.x,0,slope.y)*input.normal.y);
  let nv=clamp(dot(n,view),0,1);
  let r=reflect(-view,n);
  let fresnel=.022+.978*pow(1-nv,5);
  let reflectedDirection=vec3f(r.x,abs(r.y),r.z);
  let cloud=cloudCoordinates(reflectedDirection);
  let cover=smoothstep(.33,.64,.69*noise2(cloud*.55)+.31*noise2(cloud));
  let sky=mix(atmosphere(reflectedDirection),vec3f(.045,.066,.090),cover*.56);
  let projected=input.reflected.xy/max(.001,input.reflected.w)*vec2f(.5,-.5)+.5;
  let uv=projected+vec2f(slope.x,-slope.y)*clamp(.22-dist*.0017,.024,.15);
  let edges=min(uv,1-uv);
  let mirror=smoothstep(0,.09,min(edges.x,edges.y))*step(.001,input.reflected.w);
  let planar=displayToLinear(textureSample(mirrorMap,mirrorSampler,clamp(uv,vec2f(.001),vec2f(.999))).rgb);
  let shipArea=relative/vec2f(17.5,29);
  let reflected=mix(sky,planar,mirror*exp(-dot(shipArea,shipArea))*.72);
  let nh=max(dot(n,normalize(view+frame.sun.xyz)),0);
  let track=pow(max(dot(-view.xz/max(length(view.xz),.001),normalize(frame.sun.xz)),0),28);
  let exponent=mix(540.0,86.0,smoothstep(.08,.98,footprint));
  let glint=pow(nh,exponent)*(exponent/540.0);
  let gloss=glint*(.20+2.35*track)+.035*pow(nh,46)*track;
  let rel=relative/vec2f(6,20);
  let contact=1-.46*exp(-dot(rel,rel)*1.34);
  let sunBack=pow(max(dot(-view,frame.sun.xyz),0),4);
  let rim=smoothstep(.06,.35,1-n.y)*smoothstep(-.4,1.4,input.world.y);
  let light=(.14+.86*sunBack)*rim;
  let body=mix(vec3f(.003,.009,.018),vec3f(.008,.025,.04),smoothstep(-1.7,1.6,input.world.y))*contact+vec3f(.012,.049,.054)*light;
  // Broad, cool skylight remains visible on changing facets outside the sun track.
  let skyAxis=normalize(vec3f(-frame.sun.x,.55,-frame.sun.z));
  let skyFacet=max(0.0,dot(reflectedDirection,skyAxis));
  let skySheen=vec3f(.09,.15,.21)*skyFacet*skyFacet;
  let faceTilt=dot(slope,normalize(frame.sun.xz));
  let shallowScatter=vec3f(.009,.019,.024)*clamp(.18+1.24*faceTilt,0,.70);
  var color=mix(body+shallowScatter,reflected+skySheen,fresnel*.87+.020)+vec3f(1,.465,.17)*gloss;
  let grain=noise2(drift*vec2f(1.81,1.35));
  let flecks=mix(noise2(drift*vec2f(3.9,2.6)+6.3),.5,smoothstep(.17,.68,footprint));
  let packet=.62*noise2(drift*.123+2.1)+.38*noise2(drift*.29-4.8);
  let breaking=smoothstep(.37,.82,input.compression+.10*(packet-.48))*smoothstep(.29,.64,packet);
  // Sample breaker history in surface coordinates: triangles on the expanding
  // ocean grid can span both a breaking crest and the trough beside it.
  let parcel=input.waterParcel;
  var history=input.foam;
  if(dist<160.0){
    let closeHistory=max(field(parcel/263.0,0).a,
      max(field(parcel/79.0,1).a,field(parcel/23.0,2).a));
    history=mix(closeHistory,history,smoothstep(80.0,160.0,dist));
  }
  var shipFoam=0.0;
  if(abs(relative.x)<12 && abs(relative.y)<20){shipFoam=hullWash(relative,input.world.y);}
  if(relative.y< -11.6 && relative.y> -240 && abs(relative.x)<13-.40*relative.y){shipFoam=max(shipFoam,wake(relative));}
  let whitecaps=(1-smoothstep(130,420,dist))*smoothstep(.38,.92,frame.sea.x);
  // Wave displacement carries patches with their water parcel. Erode patches
  // from the edges as the stored crest foam decays.
  let pores=parcel-vec2f(-.08,.17)*frame.eyeTime.w;
  let pockets=noise2(pores*.61+vec2f(16,8));
  let churn=smoothstep(.24,.77,.57*pockets+.43*flecks);
  let debris=smoothstep(.25,.74,.44*grain+.56*flecks);
  let specks=mix(noise2(drift*vec2f(6.3,5.1)+8.4),.5,smoothstep(.075,.39,footprint));
  let perforation=smoothstep(.17,.67,.64*debris+.36*specks);
  let coverage=smoothstep(.17,.91,max(history,breaking)-.54*(1-churn));
  let freshFoam=coverage*smoothstep(.29,.76,input.compression)*(.38+.62*perforation);
  let residual=coverage*(1-freshFoam);
  let foam=shipFoam*(.20+.80*churn)*(.50+.50*perforation);
  let wet=smoothstep(.17,.78,.55*grain+.45*flecks);
  let bubbles=mix(vec3f(.15,.224,.27),vec3f(.73,.77,.79),wet)+vec3f(.24,.09,.016)*sunBack;
  // Submerged air leaves the sky reflection intact. Only the optically
  // thick part of a newly folding lip scatters light above the surface.
  color+=whitecaps*residual*(1-fresnel)*vec3f(.021,.046,.052);
  let sunFacing=max(dot(input.normal,frame.sun.xyz),0);
  let foamLight=vec3f(.34,.39,.43)*(.50+.50*clamp(input.normal.y,0,1))
    + vec3f(.85,.54,.30)*sunFacing;
  color=mix(color,foamLight,whitecaps*freshFoam*.93);
  color=mix(color,bubbles,clamp(foam,0,.94));
  let fog=atmosphere(vec3f(-view.x,.008,-view.z));
  return vec4f(mix(color,fog,1-exp(-dist*.00069)),1);
}
