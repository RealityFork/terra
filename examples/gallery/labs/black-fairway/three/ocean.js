import * as THREE from 'three';
import { Reflector } from 'three/addons/objects/Reflector.js';
import { atmosphereGLSL, noiseGLSL, sunlight } from './sky.js';
import { cascadeLengths, cascadeSize, shipSpeed } from './waves.js';

const vertexShader = `
uniform sampler2D uSwell, uWind, uChop;
uniform mat4 textureMatrix;
varying vec3 vWorld, vNormal;
varying vec4 vReflect;
varying float vCompression, vFoam;
attribute float aSpacing;

vec4 field(sampler2D map, vec2 p) {
  const float n = ${cascadeSize.toFixed(1)};
  #ifdef MANUAL_FLOAT_FILTER
    vec2 texel = fract(p) * n;
    vec2 uv = (floor(texel) + .5) / n;
    vec2 f = fract(texel);
    vec2 pixel = vec2(1.0/n, 0.0);
    return mix(mix(texture2D(map, uv), texture2D(map, uv+pixel.xy), f.x),
               mix(texture2D(map, uv+pixel.yx), texture2D(map, uv+pixel.xx), f.x), f.y);
  #else
    return texture2D(map, p + .5/n);
  #endif
}
void cascade(sampler2D map, vec2 p, float scale, float weight,
             inout vec3 offset, inout vec3 dx, inout vec3 dz, inout float foam) {
  if (weight < .001) return;
  vec2 uv = p / scale;
  float stepSize = max(.55, .45 * aSpacing);
  float delta = stepSize / scale;
  vec4 center = field(map, uv);
  offset += center.xyz * weight;
  dx += (field(map, uv + vec2(delta,0)).xyz - field(map, uv - vec2(delta,0)).xyz) * (weight / (2.0 * stepSize));
  dz += (field(map, uv + vec2(0,delta)).xyz - field(map, uv - vec2(0,delta)).xyz) * (weight / (2.0 * stepSize));
  foam = max(foam, center.a * weight);
}
void main() {
  vec3 p = (modelMatrix * vec4(position, 1.0)).xyz;
  vec3 offset = vec3(0), dx = vec3(1,0,0), dz = vec3(0,0,1);
  float foam = 0.0;
  float fade = 1.0 - smoothstep(260.0, 1050.0, distance(p.xz, cameraPosition.xz));
  cascade(uSwell, p.xz, ${cascadeLengths[0].toFixed(1)}, fade*(1.0-smoothstep(7.0,14.0,aSpacing)), offset, dx, dz, foam);
  cascade(uWind, p.xz, ${cascadeLengths[1].toFixed(1)}, fade*(1.0-smoothstep(1.6,4.6,aSpacing)), offset, dx, dz, foam);
  cascade(uChop, p.xz, ${cascadeLengths[2].toFixed(1)}, fade*(1.0-smoothstep(.58,1.6,aSpacing)), offset, dx, dz, foam);
  vWorld = p + offset;
  vec3 normal = cross(dz, dx);
  vNormal = normalize(vec3(normal.x, max(normal.y, .045), normal.z));
  vCompression = 1.0 - normal.y;
  vFoam = foam;
  vReflect = textureMatrix * vec4(position.xy + vec2(offset.x,-offset.z), vWorld.y, 1.0);
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}
`;
const fragmentShader = `
uniform sampler2D tDiffuse;
uniform float uTime, uSea, uSpeed;
uniform vec2 uShip;
uniform vec3 uHullPose;
varying vec3 vWorld, vNormal;
varying vec4 vReflect;
varying float vCompression, vFoam;
${noiseGLSL}
${atmosphereGLSL}

vec2 noiseSlope(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f*f*(3.0-2.0*f);
  vec2 du = 6.0*f*(1.0-f);
  float a = hash21(i), b = hash21(i+vec2(1,0));
  float c = hash21(i+vec2(0,1)), d = hash21(i+vec2(1,1));
  return du * vec2(mix(b-a,d-c,u.y),mix(c-a,d-b,u.x));
}
vec2 capillarySlope(vec2 p, vec2 wind, vec2 scale, float speed, float footprint) {
  vec2 side = vec2(-wind.y,wind.x);
  vec2 q = vec2(dot(p,wind),dot(p,side)) * scale;
  vec2 slope = noiseSlope(q - vec2(uTime*speed,0.0)) * normalize(scale);
  return (wind*slope.x + side*slope.y) * (1.0-smoothstep(.18,1.08,footprint*max(scale.x,scale.y)));
}
float wake(vec2 q) {
  float aft = -q.y-14.4;
  float lengthAft = max(aft,0.0);
  float zDrift = q.y+uTime*uSpeed*.88;
  float jitter = noise2(vec2(q.x*.55,zDrift*.39))-.5;
  float spread = 2.35 + .332*lengthAft;
  float armOffset = abs(q.x)-spread-jitter*(.7+.021*lengthAft);
  float armWidth = .48 + .025*lengthAft;
  float armDistance = armOffset/armWidth;
  float arm = exp(-armDistance*armDistance);
  float insideWedge = 1.0-smoothstep(.72,1.0,abs(q.x)/max(spread,.01));
  float troughs = .5+.5*cos(3.9*sqrt(lengthAft+1.2)-1.07*abs(q.x)+1.6*jitter);
  float traverse = pow(troughs,6.0)*insideWedge;
  float churn = exp(-abs(q.x)/(1.16+.035*lengthAft))*exp(-lengthAft*.036);
  float turbulence = .56*noise2(vec2(q.x*1.03,zDrift*.78))
                   + .44*noise2(vec2(q.x*2.17,zDrift*1.95)+12.0);
  float decay = smoothstep(-2.8,2.1,aft)*exp(-lengthAft*.021);
  return decay*(.62*arm+.53*churn+.18*traverse)*smoothstep(.23,.75,turbulence);
}
// Aerated film separates into wind-stretched rims as it leaves the crest.
float foamFilaments(vec2 p, float footprint) {
  vec2 flow = p - vec2(-.37,.84)*uTime;
  vec2 st = mat2(.48,-.877,.877,.48)*flow*vec2(2.54,1.49);
  vec2 warp = vec2(noise2(st*.51),noise2(st*.62+vec2(8.6,2.3)))-.5;
  float density = noise2(st+1.61*warp);
  float flecks = noise2(st*1.72+vec2(7.9,11.3));
  float contour = abs(density-.54-.08*flecks);
  float width = clamp(footprint*.12,.013,.063);
  float rim = 1.0-smoothstep(.025,.047+width,contour);
  return rim*smoothstep(.37,.72,flecks)*(1.0-smoothstep(.48,1.65,footprint));
}
float hullWash(vec2 q, float waterHeight) {
  // Water height relative to the moving hull, including the pitch and roll offsets.
  float localHeight = clamp(waterHeight-uHullPose.x+q.y*uHullPose.y-q.x*uHullPose.z,-2.4,2.4);
  float bowSide = smoothstep(-2.5,3.5,q.y);
  float z = q.y-localHeight*mix(-.16,.62,bowSide);
  float u = clamp(abs(z+1.10)/mix(15.7,16.45,bowSide),0.0,1.0);
  float beam = 3.97*pow(max(0.0,1.0-pow(u,3.45)),mix(.67,.88,bowSide));
  beam = max(0.0,beam+localHeight*.38*(1.0-smoothstep(.85,1.0,u)));
  float edge = abs(q.x)-beam;
  float front = smoothstep(3.0,14.9,z);
  float waterline = smoothstep(-17.2,-14.6,z)*(1.0-smoothstep(15.1,16.4,z));
  float crawl = noise2(vec2(q.x*1.14,z*.75+uTime*2.92));
  float bursts = noise2(vec2(q.x*2.15,z*1.86+uTime*5.3)+8.0);
  float bankDistance = (edge-.26-.49*front)/(.50+.68*front);
  float fanDistance = (edge-1.22-.42*front)/(.84+.50*front);
  float bank = exp(-bankDistance*bankDistance);
  float fan = exp(-fanDistance*fanDistance);
  float wash = waterline*(.52+.57*front)*bank*(.35+.65*crawl);
  float spit = waterline*front*fan*smoothstep(.36,.80,.56*bursts+.44*crawl);
  return clamp(wash + .47*spit,0.0,1.0);
}
void main() {
  vec2 p = vWorld.xz;
  vec2 relative = p-uShip;
  vec3 V = normalize(cameraPosition-vWorld);
  float dist = distance(cameraPosition,vWorld);
  float footprint = length(fwidth(p));
  vec2 swellDrift = p - vec2(-.27,.63)*uTime;
  vec2 warp = vec2(noise2(swellDrift*.16+11.0),noise2(swellDrift*.20-18.0))-.5;
  vec2 q = p+5.6*warp;
  float windPatch = mix(.71,1.25,noise2(swellDrift*.058));
  vec2 micro = .173*capillarySlope(q,vec2(-.49,.872),vec2(.49,.16),.67,footprint)
             + .155*capillarySlope(p-3.7*warp,vec2(.73,.683),vec2(.94,.43),1.18,footprint)
             + .145*capillarySlope(q+8.5,vec2(-.71,.704),vec2(1.87,.93),2.26,footprint)
             + .122*capillarySlope(p+2.7*warp,vec2(.86,-.51),vec2(3.8,2.3),3.55,footprint)
             + .083*capillarySlope(p-1.1*warp,vec2(.19,.98),vec2(7.9,3.2),4.8,footprint);
  micro *= windPatch*(.58+.46*uSea);
  vec3 N = normalize(vNormal + vec3(micro.x,0,micro.y));
  float nv = clamp(dot(N,V),0.0,1.0);
  vec3 R = reflect(-V,N);
  float fresnel = .022 + .978 * pow(1.0-nv,5.0);
  vec3 reflectedDirection = vec3(R.x,abs(R.y),R.z);
  vec3 sky = atmosphere(reflectedDirection);
  vec2 cloudUv = cloudCoordinates(reflectedDirection);
  float reflectedCover = smoothstep(.33,.64,.69*noise2(cloudUv*.55)+.31*noise2(cloudUv));
  sky = mix(sky,vec3(.045,.066,.090),reflectedCover*.56);
  vec2 projected = vReflect.xy / max(.001,vReflect.w);
  vec3 viewSlopes = mat3(viewMatrix)*vec3(micro.x+.35*vNormal.x,0.0,micro.y+.35*vNormal.z);
  vec2 distortion = vec2(viewSlopes.x,viewSlopes.z)*clamp(.28-dist*.0017,.024,.18);
  vec2 uv = projected + distortion;
  vec2 edges = min(uv,1.0-uv);
  float mirror = smoothstep(.0,.09,min(edges.x,edges.y))*step(.001,vReflect.w);
  vec3 planar = texture2D(tDiffuse,clamp(uv,.001,.999)).rgb;
  // Retain the hull in the reflection and sample the sky direction separately.
  vec2 hullDistance = relative/vec2(17.5,29.0);
  float hullMirror = exp(-dot(hullDistance,hullDistance));
  vec3 reflected = mix(sky,planar,mirror*hullMirror*.66);
  vec3 H = normalize(V+uSun);
  float nh = max(dot(N,H),0.0);
  vec2 viewHeading = -V.xz/max(length(V.xz),.001);
  float track = pow(max(dot(viewHeading,normalize(uSun.xz)),0.0),28.0);
  float facets = smoothstep(.28,.78,noise2(swellDrift*vec2(1.21,.92)));
  float glint = pow(nh,620.0)*(.31+.69*facets);
  float gloss = glint*(.20+2.35*track) + .035*pow(nh,46.0)*track;
  vec2 rel = relative/vec2(6.0,20.0);
  float contactShadow = 1.0 - .46 * exp(-dot(rel,rel)*1.34);
  float sunBack = pow(max(dot(-V,uSun),0.0),4.0);
  float rim = smoothstep(.06,.35,1.0-N.y) * smoothstep(-.4,1.4,vWorld.y);
  float forwardLight = (.14+.86*sunBack)*rim;
  float waterDepth = smoothstep(-1.7,1.6,vWorld.y);
  vec3 body = mix(vec3(.003,.009,.018),vec3(.007,.022,.036),waterDepth);
  body = body*contactShadow + vec3(.012,.049,.054)*forwardLight;
  vec3 color = mix(body,reflected,fresnel*.87 + .020) + vec3(1.0,.465,.17)*gloss;
  float grain = noise2(swellDrift*vec2(1.81,1.35));
  float flecks = mix(noise2(swellDrift*vec2(3.9,2.6)+6.3),.5,smoothstep(.17,.68,footprint));
  float packet = .62*noise2(swellDrift*.123+2.1) + .38*noise2(swellDrift*.29-4.8);
  float compression = vCompression + .10*(packet-.48);
  float breaking = smoothstep(.37,.82,compression) * smoothstep(.29,.64,packet);
  float film = max(.78*vFoam, breaking);
  float shipFoam = 0.0;
  if (abs(relative.x) < 12.0 && abs(relative.y) < 20.0) shipFoam = hullWash(relative,vWorld.y);
  if (relative.y < -11.6 && relative.y > -240.0 && abs(relative.x) < 13.0-.40*relative.y) {
    shipFoam = max(shipFoam,wake(relative));
  }
  float whitecaps = (1.0-smoothstep(130.0,420.0,dist)) * smoothstep(.38,.92,uSea);
  float lace = 0.0;
  if (max(film,shipFoam) > .005) lace = foamFilaments(p,footprint);
  float debris = smoothstep(.25,.74,.44*grain+.56*flecks);
  float specks = mix(noise2(swellDrift*vec2(6.3,5.1)+8.4),.5,smoothstep(.075,.39,footprint));
  float perforation = smoothstep(.17,.67,.64*debris+.36*specks);
  float foam = whitecaps * max(breaking*(.20+.78*perforation),film*(.11+.49*debris+.56*lace));
  foam = max(foam,shipFoam*clamp(.31+.57*debris+.44*lace,0.0,1.0));
  float wet = smoothstep(.17,.78,.55*grain+.45*flecks);
  vec3 bubbles = mix(vec3(.15,.224,.27),vec3(.73,.77,.79),wet);
  bubbles += vec3(.24,.09,.016)*sunBack;
  color = mix(color,bubbles,clamp(foam,0.0,.94));
  vec3 fog = atmosphere(vec3(-V.x,.008,-V.z));
  color = mix(color,fog,1.0-exp(-dist*.00069));
  gl_FragColor = vec4(color,1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

function oceanGrid() {
  const side = 254;
  const geometry = new THREE.PlaneGeometry(2, 2, side, side);
  const position = geometry.getAttribute('position');
  const spacing = new Float32Array(position.count);
  // Fine mesh at the waterline, with wavelength filtering as the grid opens out.
  const spread = v => Math.sign(v) * (Math.abs(v) * 68 + Math.pow(Math.abs(v), 11) * 7400);
  const localSpacing = v => (68 + 81400 * Math.pow(Math.abs(v), 10)) * 2 / side;
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i);
    const z = position.getY(i);
    spacing[i] = Math.max(localSpacing(x), localSpacing(z));
    position.setXY(i, spread(x), spread(z));
  }
  geometry.setAttribute('aSpacing', new THREE.BufferAttribute(spacing, 1));
  return geometry;
}

export function createOcean(spectrum, floatLinear) {
  const ocean = new Reflector(oceanGrid(), {
    clipBias: .001,
    textureWidth: 768,
    textureHeight: 448,
    multisample: 0,
    shader: {
      name: 'BlackwaterOcean',
      uniforms: {
        color: { value: null }, tDiffuse: { value: null }, textureMatrix: { value: null },
        uSun: { value: sunlight }, uTime: { value: 0 }, uSea: { value: 1 },
        uSpeed: { value: shipSpeed }, uShip: { value: new THREE.Vector2() },
        uHullPose: { value: new THREE.Vector3() },
      },
      vertexShader, fragmentShader,
    },
  });
  const [swell, wind, chop] = spectrum.textures;
  Object.assign(ocean.material.uniforms, {
    uSwell: { value: swell }, uWind: { value: wind }, uChop: { value: chop },
  });
  if (!floatLinear) ocean.material.defines = { MANUAL_FLOAT_FILTER: 1 };
  ocean.rotation.x = -Math.PI / 2;
  ocean.frustumCulled = false;
  return ocean;
}
