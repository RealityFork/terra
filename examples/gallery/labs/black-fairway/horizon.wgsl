// Build an HDR environment on the device. Integrate the cloud layer only once,
// then let the sky, reflected rays and the ship's mirror pass share the result.
@group(0) @binding(0) var cells: texture_3d<f32>;
@group(0) @binding(1) var linearRepeat: sampler;
@group(0) @binding(2) var panorama: texture_storage_2d<rgba16float,write>;
struct Lights { sun:vec4f, moon:vec4f };
@group(0) @binding(3) var<uniform> lights: Lights;
const pi=3.14159265359;

fn noise(p:vec3f)->f32{
  return textureSampleLevel(cells,linearRepeat,p/64.0,0).x;
}
fn cloud(p:vec3f)->f32 {
  let band=smoothstep(.0,.22,p.y)*(1-smoothstep(.38,1.,p.y));
  let q=p*vec3f(1.68,1.6,1.68)+vec3f(8.7,23.2,6.1);
  let large=noise(q);
  let lumps=noise(q*2.37+3.1*large);
  let grit=noise(q*6.79+lumps*1.22);
  let curl=noise(q*18.9+grit*1.06);
  let mass=large*.505+lumps*.247+grit*.161+curl*.087;
  return smoothstep(.495,.675,mass+band*.22-.203);
}
fn cumulus(ray:vec3f, mu:f32, backdrop:vec3f, jitter:f32)->vec4f {
  // Intersect a slab over a gently curved horizon. Near the horizon the
  // distant cloud banks merge into aerial perspective.
  let height=max(.075,sqrt(ray.y*ray.y+.0047));
  let near=.98/height;
  let stride=.84/(height*36.);
  let ds=ray.xz*stride;
  let sunset=pow(mu,5.);
  let forward=pow(mu,45.);
  let skyLight=mix(vec3f(.064,.13,.255),vec3f(.157,.136,.185),sunset);
  let warm=vec3f(2.95,.96,.29)*(1.+3.7*forward);
  let gap=.97*smoothstep(.975,.998,mu);
  var through=1.;
  var radiance=vec3f(0);
  for(var i=0;i<36;i++){
    let f=(f32(i)+jitter)/36.;
    let xz=ray.xz*near+ds*(f32(i)+jitter);
    let p=vec3f(xz.x,f,xz.y);
    let rho=max(0.,cloud(p)-gap);
    if(rho>.005){
      let along=lights.sun.xyz*vec3f(1.,1./.84,1.);
      let optical=cloud(p+.15*along)*.94+cloud(p+.38*along)*1.32
                 +cloud(p+.78*along)*1.85+cloud(p+1.6*along)*1.5;
      let direct=exp(-3.45*optical)+.115*exp(-.85*optical);
      let fill=skyLight*(.40+.74*f)+vec3f(.085,.028,.022)*sunset;
      let sunlit=warm*(.36+.84*sunset)*direct*(.74+.46*f);
      let alpha=1.-exp(-rho*stride*11.);
      radiance+=through*alpha*(fill+sunlit);
      through*=1.-alpha;
      if(through<.008){break;}
    }
  }
  let color=radiance+through*backdrop;
  let fade=smoothstep(.037,.193,ray.y);
  return vec4f(mix(backdrop,color,fade),mix(1.,through,fade));
}

// A distant chain of overlapping rock faces. Work on a circular domain
// so a complete orbit has no seam behind the camera.
fn coast(bearing:vec2f,alt:f32,lit:f32,base:vec4f)->vec4f {
  var color=base;
  let channel=length(bearing-lights.sun.xz);
  let side=dot(bearing,vec2f(lights.sun.z,-lights.sun.x));
  for(var i=0;i<3;i++){
    let layer=f32(i);
    let p=vec3f(bearing*(7.+layer*2.),layer*13.5+5.7);
    let shoulder=.5+.5*abs(sin(6.*side+1.6*layer));
    let ridge=abs(noise(p)-.5)*.8+noise(p*2.37)*.48+noise(p*5.61)*.19
        +noise(p*14.1)*.095+noise(p*37.)*.054+noise(p*97.)*.03;
    let opening=smoothstep(.088+.079*layer,.48+.19*layer,channel);
    let bias=select(.81,1.,side>0.);
    let outline=(.216-layer*.042)*bias*opening*(ridge-.17+.16*shoulder)
      -(.013+layer*.009);
    let edge=1.-smoothstep(outline-.0013,outline+.0013,alt);
    let veil=exp(-max(alt,0.)*(22.+layer*8.));
    let fog=mix(vec3f(.158,.328,.501),vec3f(1.22,.418,.165),lit*lit);
    let erosion=noise(p*22.+vec3f(alt*40.,0.,0.))*.54+noise(p*51.)*.46;
    let rock=mix(vec3f(.021,.067,.129),vec3f(.008,.015,.037),layer*.5)*(.61+erosion*.76);
    let scatter=(.36-.17*layer)+veil*(.55-.16*layer);
    let night=.0025+scatter*(.022+.032*lit)+erosion*.002;
    color=mix(color,vec4f(mix(rock,fog,scatter),night),edge);
  }
  return color;
}

// The same optical depths serve the night sky. Store its luminance in
// the unused alpha channel so both lighting presets share a single lookup.
fn moonlight(d:vec3f,clouds:vec4f,pixel:vec2u)->f32{
  let radius=length(d-lights.moon.xyz);
  let disc=1.-smoothstep(.025,.027,radius);
  let halo=.255*exp(-radius*15.)+1.6*exp(-radius*91.);
  let clear=max(clouds.a,smoothstep(.985,.999,dot(d,lights.moon.xyz)));
  var hash=pixel.x+4096u*pixel.y;
  hash=(hash^(hash>>16u))*0x7feb352du;
  hash=(hash^(hash>>15u))*0x846ca68bu;
  let seed=f32(hash^(hash>>16u))/4294967296.;
  let stars=pow(seed,374.)*smoothstep(.095,.41,d.y)*.61;
  let dust=pow(noise(d*9.1+32.),4.)*.044;
  let sky=.006+.086*exp(-d.y*9.)+dust;
  let maria=noise(d*107.)*.73+noise(d*238.)*.27;
  let face=disc*(.69+smoothstep(.28,.69,maria)*2.65);
  let bank=.004+.044*min(4.,clouds.g);
  return mix(bank,sky+halo+face+stars,clear)+halo*.36;
}

@compute @workgroup_size(8,8)
fn paintSky(@builtin(global_invocation_id) id:vec3u){
  let dims=textureDimensions(panorama);
  if(any(id.xy>=dims)){return;}
  let uv=(vec2f(id.xy)+.5)/vec2f(dims);
  let bearing=vec2f(sin((uv.x-.5)*2.*pi),cos((uv.x-.5)*2.*pi));
  let a=uv.y*1.57079633;
  let d=vec3f(bearing.x*cos(a),sin(a),bearing.y*cos(a));
  let mu=clamp(dot(d,lights.sun.xyz),0.,1.);
  let sunward=pow(mu,6.);
  let horizon=mix(vec3f(.50,.75,.98),vec3f(4.3,.96,.205),pow(mu,11.));
  let zenith=vec3f(.009,.058,.139);
  let air=mix(zenith,horizon,exp(-d.y*8.3))
    +vec3f(.10,.059,.069)*sunward*exp(-abs(.20-d.y)*11.);
  let aureole=vec3f(1.,.361,.082)*(.68*pow(mu,51.)+2.69*pow(mu,440.)+11.8*pow(mu,2760.));
  let jitter=textureLoad(cells,vec3i(vec2i(id.xy & vec2u(63)),2),0).x;
  let clouds=cumulus(d,mu,air+aureole,.31+.38*jitter);
  var hdr=clouds.rgb;
  // Angular distance avoids precision loss at the centre of the solar disc.
  hdr+=vec3f(38.,23.,9.)*(1.-smoothstep(.015,.0169,length(d-lights.sun.xyz)));
  var both=vec4f(hdr,moonlight(d,clouds,id.xy));
  if(a<.50){both=coast(bearing,a,sunward,both);}
  textureStore(panorama,id.xy,both);
}
