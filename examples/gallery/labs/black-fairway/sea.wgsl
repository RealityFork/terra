struct Frame {
  clip: mat4x4f,
  inverseClip: mat4x4f,
  mirror: mat4x4f,
  eyeTime: vec4f,
  sea: vec4f,
  hull: vec4f,
  sun: vec4f,
  moon: vec4f,
};
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var fields: texture_2d_array<f32>;
@group(0) @binding(2) var fieldSampler: sampler;
@group(0) @binding(3) var mirrorMap: texture_2d<f32>;
@group(0) @binding(4) var mirrorSampler: sampler;
@group(0) @binding(5) var horizonMap: texture_2d<f32>;
@group(0) @binding(6) var horizonSampler: sampler;
@group(0) @binding(7) var foamNoise: texture_3d<f32>;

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
fn sunDot(d: vec3f) -> f32 { return max(dot(d,frame.sun.xyz),0); }
fn environment(ray:vec3f)->vec3f {
  let d=normalize(vec3f(ray.x+1e-7,max(.0,ray.y),ray.z));
  let azimuth=atan2(d.x,d.z)*.15915494+.5;
  let elevation=asin(clamp(d.y,0.,1.))*.63661977;
  let uv=vec2f(azimuth,elevation);
  // Only the upper clouds drift. Keep the sun and the coastline fixed.
  let drift=(1.-frame.moon.w)*smoothstep(.19,.36,d.y)*(1.-smoothstep(.97,.998,dot(d,frame.sun.xyz)));
  let wind=drift*vec2f(.0048*sin(.071*frame.eyeTime.w),.0008*sin(azimuth*12.566+.13*frame.eyeTime.w));
  let atlas=textureSampleLevel(horizonMap,horizonSampler,uv+wind,0);
  let clear=atlas.rgb;
  if(frame.moon.w>0.){
    let hue=mix(vec3f(.26,.72,1.64),vec3f(.79,1.,1.16),smoothstep(.032,.72,atlas.a));
    return hue*atlas.a*(1.-.42*smoothstep(1.,1.69,frame.sea.x));
  }
  let gale=smoothstep(1.,1.69,frame.sea.x);
  let squall=mix(vec3f(.09,.145,.215),vec3f(.53,.48,.46),pow(sunDot(d),12.));
  let cold=clear*vec3f(.25,.36,.53)+squall*.27;
  return mix(clear,cold,gale*.88);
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
  return vec4f(environment(d),1.);
}

fn field(p: vec2f, band: i32) -> vec4f {
  return textureSampleLevel(fields,fieldSampler,p+vec2f(.5/64),band,0);
}
struct Surface { offset: vec3f, dx: vec3f, dz: vec3f, foam: f32 };
fn cascade(surface: Surface, p: vec2f, band: i32, tile: f32, spacing: f32, weight: f32) -> Surface {
  if(weight < .001){return surface;}
  let uv=p/tile;
  let stepSize=max(.32,.45*spacing);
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
  let offshore=smoothstep(24,85,length(xz-vec2f(0,frame.sea.w)))
    *smoothstep(8.,45.,distance(xz,frame.eyeTime.xz));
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
// Band-limit each scale in metres, including the vertical part of the face.
fn foamGrain(p:vec3f,frequency:f32,pixel:f32)->f32 {
  let fade=smoothstep(.44,1.18,frequency*pixel);
  let sample=textureSampleLevel(foamNoise,fieldSampler,p*(frequency/64.),0).r;
  return mix(sample,.5,fade);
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
  let detailFade=(1-smoothstep(.13,.62,rippleFootprint))*(.39+.16*gust);
  let micro=windPatch*(
    .054*capillary(q,vec2f(-.49,.872),vec2f(2.4,.84),2.26,footprint)
    +.027*capillary(p+.36*warp,vec2f(-.67,.742),vec2f(9.7,2.1),4.28,footprint)
    +.014*capillary(p-.62*warp,vec2f(-.33,.944),vec2f(22.,7.4),6.38,footprint));
  let distant=smoothstep(80.,225.,dist);
  let swellSlope=noiseSlope(p*vec2f(.11,.29)-vec2f(0,.35)*frame.eyeTime.w);
  let slope=rippleN.xz/max(.38,rippleN.y)*detailFade+micro+.062*swellSlope*distant;
  let n=normalize(input.normal+vec3f(slope.x,0,slope.y)*input.normal.y);
  let facing=clamp(dot(n,view),0.,1.);
  let r=reflect(-view,n);
  let fresnel=.022+.978*pow(1.-facing,5.);
  // Keep the troughs dark when a ray is facing back into the water.
  let sky=environment(r);
  let projected=input.reflected.xy/max(.001,input.reflected.w)*vec2f(.5,-.5)+.5;
  let uv=projected+vec2f(slope.x,-slope.y)*clamp(.17-dist*.0015,.018,.115);
  let edges=min(uv,1-uv);
  let mirror=smoothstep(0,.09,min(edges.x,edges.y))*step(.001,input.reflected.w);
  let planar=displayToLinear(textureSampleLevel(mirrorMap,mirrorSampler,clamp(uv,vec2f(.001),vec2f(.999)),0).rgb);
  // The reflection extends toward a low camera, well beyond the hull footprint.
  let onAxis=length(relative-view.xz*max(0.,dot(relative,view.xz)));
  let shipArea=relative/vec2f(12.,26.);
  let falloff=max(exp(-dot(shipArea,shipArea)),exp(-onAxis*onAxis*.009)*exp(-length(relative)*.029));
  let reflected=mix(sky,planar,mirror*falloff*.93);
  let night=frame.moon.w;
  let sun=mix(frame.sun.xyz,frame.moon.xyz,night);
  let nh=max(dot(n,normalize(view+sun)),0.);
  let track=max(dot(normalize(-view.xz+vec2f(.0001)),normalize(sun.xz)),0.);
  let swell=smoothstep(.25,1.66,frame.sea.x);
  let sunBack=pow(max(dot(-view,sun),0.),4.);
  let rel=relative/vec2f(6.,19.);
  let openSea=1.-exp(-dot(rel,rel));
  let height=smoothstep(-1.35,1.8,input.world.y);
  let crest=height*smoothstep(.04,.44,1.-input.normal.y+input.compression*.17);
  let facingLight=clamp(.24-dot(input.normal.xz,sun.xz)*.95,0.,1.);
  let deep=mix(vec3f(.0004,.007,.018),vec3f(.002,.037,.058),height);
  let transmission=vec3f(.008,.193,.153)*crest*(.24+1.11*sunBack)*(.32+.68*facingLight);
  let body=(deep+transmission+vec3f(.0004,.007,.010)*windPatch)*(.18+.82*openSea)*(1.-.865*night);
  let bounce=mix(body*1.26,reflected*vec3f(.84,.95,1.),smoothstep(-.005,.148,r.y));
  // Reduce skylight close to the planks and under the overhanging sails.
  let shelter=relative/vec2f(11.,19.);
  let visibility=1.-.7*exp(-dot(shelter,shelter));
  // A wider lobe resolves highlights at grazing angles.
  let sharpness=mix(1800.,130.,smoothstep(.035,.68,footprint));
  let width=pow(track,60.);
  let spec=pow(nh,sharpness)*(.24+14.9*width)*sqrt(sharpness/1800.);
  let gold=mix(vec3f(1.,.447,.127),vec3f(.095,.174,.26),night)*(1.08-.66*swell);
  let film=spec+.48*pow(nh,114.)*width+.006*pow(nh,11.)*sunBack;
  var color=mix(body,bounce,fresnel*.834+.012)*visibility+gold*film*(.08+.92*openSea);
  // Advect the foam with the long swell. Short breaking waves have nearly
  // vertical faces, so projecting their foam onto XZ would smear it downhill.
  let parcel=input.waterParcel;
  let swellField=field(parcel/263.,0);
  let local=input.world-swellField.xyz;
  let surface=vec3f(mix(parcel,local.xz,.62),local.y);
  let dx=dpdx(surface);
  let dy=dpdy(surface);
  let pixel=sqrt(.5*(dot(dx,dx)+dot(dy,dy)));
  let flow=surface-vec3f(-.08,.17,0.)*frame.eyeTime.w;
  // Rotate the volume between scales to break up the lattice on steep faces.
  let tilted=(2.*dot(flow,vec3f(1,2,2))/9.)*vec3f(1,2,2)-flow;
  let pockets=foamGrain(flow,.86,pixel);
  let grain=foamGrain(tilted,3.54,pixel);
  let flecks=foamGrain(flow.zxy+.12*grain,8.52,pixel);
  let specks=foamGrain(tilted.yzx+.042*flecks,17.4,pixel);
  let fizz=foamGrain(flow+.019*specks,38.3,pixel);
  let packet=.62*noise2(drift*.123+2.1)+.38*noise2(drift*.29-4.8);
  let breaking=smoothstep(.37,.82,input.compression+.10*(packet-.48))*smoothstep(.29,.64,packet);
  var history=input.foam;
  if(dist<160.0){
    let closeHistory=max(swellField.a,max(field(parcel/79.0,1).a,field(parcel/23.0,2).a));
    history=mix(closeHistory,history,smoothstep(80.0,160.0,dist));
  }
  var shipFoam=0.0;
  if(abs(relative.x)<12 && abs(relative.y)<20){shipFoam=hullWash(relative,input.world.y);}
  if(relative.y< -11.6 && relative.y> -240 && abs(relative.x)<13-.40*relative.y){shipFoam=max(shipFoam,wake(relative));}
  let whitecaps=(1-smoothstep(130,420,dist))*smoothstep(.38,.92,frame.sea.x);
  // Keep the broad breaker history, cut small holes into its thinning rim.
  let churn=smoothstep(.29,.71,.58*pockets+.42*grain);
  let perforation=smoothstep(.365,.645,.19*grain+.38*flecks+.27*specks+.16*fizz);
  let coverage=smoothstep(.12,.80,max(history,breaking)-.35*(1.-churn));
  let freshFoam=coverage*smoothstep(.31,.81,input.compression)*(.19+.81*perforation);
  let residual=coverage*(1-freshFoam);
  let foam=shipFoam*(.8+1.1*churn)*(.66+.34*perforation);
  let wet=smoothstep(.17,.78,.55*grain+.45*flecks);
  let sunFacing=max(dot(input.normal,frame.sun.xyz),0.);
  let foamLight=(vec3f(.39,.50,.61)*(.52+.48*clamp(input.normal.y,0.,1.))
    +vec3f(1.34,.71,.29)*(sunFacing+.22*sunBack))*(1.-.923*night);
  let bubbles=mix(vec3f(.045,.147,.175)*(1.-.9*night),foamLight,wet);
  // The porous fringe trails the crest as water flows away from the hull.
  let lace=smoothstep(.463,.68,.34*flecks+.4*specks+.26*fizz);
  let spindrift=whitecaps*coverage*lace*smoothstep(.27,.61,input.compression);
  color+=whitecaps*residual*(1.-fresnel)*vec3f(.021,.071,.089)*(1.-.86*night);
  color=mix(color,foamLight,min(.93,spindrift*.65+whitecaps*freshFoam*.68));
  color=mix(color,bubbles,clamp(foam,0.,.94));
  // Bioluminescence follows breaking crests, their decaying foam and the wake.
  if(night>0.){
    let light=vec3f(.004,.84,1.31);
    let flash=(.27+.54*lace)*(.42+.58*churn);
    let agitation=whitecaps*(.23*residual+1.12*freshFoam+.32*crest*churn)+foam*1.9;
    color+=light*agitation*flash;
  }
  let haze=mix(mix(vec3f(.15,.256,.374),vec3f(1.55,.63,.183),pow(track,8.)),vec3f(.009,.039,.096),night);
  return vec4f(mix(color,haze,.78*(1.-exp(-dist*.0017))),1.);
}
