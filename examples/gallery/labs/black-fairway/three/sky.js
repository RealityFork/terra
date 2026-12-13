import * as THREE from 'three';

export const sunlight = new THREE.Vector3(-0.48, 0.087, -0.88).normalize();

export const noiseGLSL = `
float hash21(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * .1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float noise2(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1,0)), u.x),
             mix(hash21(i + vec2(0,1)), hash21(i + vec2(1,1)), u.x), u.y);
}
float fbm(vec2 p) {
  float total = 0.0, weight = 0.51;
  for (int i = 0; i < 5; i++) {
    total += noise2(p) * weight;
    p = mat2(1.64, -1.27, 1.27, 1.64) * p + vec2(12.2, 4.1);
    weight *= .49;
  }
  return total;
}
`;
export const atmosphereGLSL = `
uniform vec3 uSun;
float towardsSun(vec3 d) { return max(dot(d, uSun), 0.0); }
vec3 atmosphere(vec3 d) {
  float elevation = max(d.y, 0.0);
  float sun = towardsSun(d);
  vec3 zenith = vec3(.036,.075,.129);
  vec3 horizon = mix(vec3(.114,.164,.225),vec3(.54,.281,.126),pow(sun,11.0));
  vec3 air = mix(zenith,horizon,exp(-elevation*5.4));
  air += vec3(.89,.31,.085)*(.12*pow(sun,16.0) + .53*pow(sun,104.0));
  return air;
}
vec2 cloudCoordinates(vec3 d) {
  return d.xz / (max(d.y,.0)+.15) * vec2(2.15,2.85) + vec2(7.6,-3.0);
}
`;
const skyFragment = `
varying vec3 vDir;
${noiseGLSL}
${atmosphereGLSL}
vec3 clouds(vec3 d, vec3 air) {
  float sun = towardsSun(d);
  vec2 sheet = cloudCoordinates(d);
  float broad = fbm(sheet*.51);
  vec2 warped = sheet + .8*vec2(broad,noise2(sheet*.59+4.6));
  float detail = fbm(warped);
  float density = mix(detail,broad,.31);
  float sunGap = .09*pow(sun,95.0) + .07*pow(sun,370.0);
  float cover = smoothstep(.31+sunGap,.59+sunGap,density);
  float edgeShade = fbm(warped+vec2(-.28,-.51));
  float lit = smoothstep(-.08,.10,detail-edgeShade);
  float warm = pow(sun,15.0);
  vec3 shadow = mix(vec3(.020,.034,.055),vec3(.062,.040,.037),warm);
  vec3 lining = mix(vec3(.108,.165,.231),vec3(.95,.41,.116),warm);
  vec3 layer = mix(shadow,lining,lit*(1.0-.66*cover));
  float heightFade = smoothstep(-.004,.055,d.y);
  float veil = smoothstep(.51,.71,fbm(sheet*vec2(1.7,3.5)+vec2(31.0,9.0)));
  vec3 veilColor = mix(vec3(.114,.139,.174),vec3(.69,.294,.10),warm);
  air = mix(air,veilColor,veil*.49*heightFade);
  return mix(air,layer,cover*heightFade*.97);
}
void main() {
  vec3 d = normalize(vDir);
  vec3 air = atmosphere(d);
  float sun = towardsSun(d);
  air += vec3(9.5,5.9,2.7)*smoothstep(.99982,.99989,sun);
  gl_FragColor = vec4(clouds(d, air), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

export function createSky() {
  const material = new THREE.ShaderMaterial({
    uniforms: { uSun: { value: sunlight } },
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = position;
        vec4 clip = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        gl_Position = clip.xyww;
      }
    `,
    fragmentShader: skyFragment,
    side: THREE.BackSide,
    depthWrite: false,
  });
  const sky = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), material);
  sky.frustumCulled = false;
  sky.renderOrder = -10;
  return sky;
}
