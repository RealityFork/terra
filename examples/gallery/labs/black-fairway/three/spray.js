import * as THREE from 'three';
import { sunlight } from './sky.js';

const capacity = 1300;
const vertexShader = `
attribute vec2 aSpray;
uniform float uBufferHeight;
varying float vOpacity, vMist;
void main() {
  vec4 p = modelViewMatrix * vec4(position, 1.0);
  vOpacity = aSpray.y;
  vMist = smoothstep(.17,.7,aSpray.x);
  gl_PointSize = clamp(aSpray.x * uBufferHeight * projectionMatrix[1][1] / max(-2.0*p.z,.01),1.0,33.0);
  gl_Position = projectionMatrix * p;
}
`;
const fragmentShader = `
uniform vec3 uSun;
varying float vOpacity, vMist;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  p.x += .27 * p.y;
  p.y *= mix(1.0,1.38,vMist);
  float r = dot(p,p);
  float cover = mix(1.0-smoothstep(.24,.95,r), exp(-4.3*r)*(1.0-smoothstep(.70,1.0,r)), vMist);
  float light = .5 + .5 * dot(vec2(-.3,.72),p);
  vec3 droplet = mix(vec3(.35,.49,.57),vec3(.90,.95,1.0),light);
  vec3 reflectedSun = mix(vec3(.60,.72,.78), vec3(.98,.76,.54), clamp(1.0 - 4.0*uSun.y,0.0,1.0));
  gl_FragColor = vec4(mix(droplet,reflectedSun,vMist*.64),vOpacity*cover);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

export function createSpray(spectrum) {
  const positions = new Float32Array(capacity * 3);
  const appearances = new Float32Array(capacity * 2);
  const velocity = new Float32Array(capacity * 3);
  const lifetime = new Float32Array(capacity);
  const remaining = new Float32Array(capacity);
  const geometry = new THREE.BufferGeometry();
  const position = new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage);
  const appearance = new THREE.BufferAttribute(appearances, 2).setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute('position', position);
  geometry.setAttribute('aSpray', appearance);
  const material = new THREE.ShaderMaterial({
    uniforms: { uBufferHeight: { value: 720 }, uSun: { value: sunlight } },
    vertexShader, fragmentShader,
    transparent: true, depthWrite: false,
  });
  const points = new THREE.Points(geometry, material);
  points.layers.set(1);
  points.frustumCulled = false;
  points.renderOrder = 3;

  let cursor = 0;
  let bowCarry = 0;
  let waveCarry = 0;
  let seed = 7823;
  const here = new THREE.Vector4();
  const ahead = new THREE.Vector4();
  const cross = new THREE.Vector4();

  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }

  function emit(x, y, z, vx, vy, vz, diameter, duration) {
    const at = cursor++ % capacity;
    const p = 3 * at;
    positions[p] = x;
    positions[p + 1] = y;
    positions[p + 2] = z;
    velocity[p] = vx;
    velocity[p + 1] = vy;
    velocity[p + 2] = vz;
    appearances[2 * at] = diameter;
    remaining[at] = lifetime[at] = duration;
  }

  return {
    points,
    resize(height) {
      material.uniforms.uBufferHeight.value = height;
    },
    update(dt, sea, ship, camera) {
      if (dt <= 0) return;
      const z = ship.position.z;
      const bowZ = z + 14.5;
      const relativeBowY = ship.position.y - 14.5 * Math.sin(ship.rotation.x);
      const water = spectrum.waterHeight(0, bowZ);
      const impact = THREE.MathUtils.smoothstep(water - relativeBowY, -.72, 1.15);
      bowCarry += dt * (18 + 300 * impact) * (.48 + .46 * sea);
      while (bowCarry >= 1) {
        bowCarry--;
        const side = random() < .5 ? -1 : 1;
        const x = side * (1.85 + 1.47 * random());
        const forward = bowZ - 1.45 + 2.28 * random();
        const y = spectrum.waterHeight(x, forward);
        const mist = random() < .38;
        emit(x, y + .15, forward, side * (1.55 + 3.6 * random()) - .72,
          1.65 + random() * (2.2 + 3.9 * impact), -1.9 + 3.8 * random(),
          mist ? .56 + .84 * random() : .065 + .14 * random(), .35 + .58 * random());
      }

      waveCarry += dt * 240 * THREE.MathUtils.smoothstep(sea, .62, 1.36);
      while (waveCarry >= 1) {
        waveCarry--;
        const x = camera.position.x * .42 + (random() - .5) * 128;
        const pz = z + (camera.position.z - z) * .42 + (random() - .5) * 132;
        spectrum.sample(x, pz, here);
        if (here.y < .28) continue;
        const step = .75;
        spectrum.sample(x, pz + step, ahead);
        spectrum.sample(x + step, pz, cross);
        const xx = (cross.x - here.x) / step;
        const xz = (ahead.x - here.x) / step;
        const zx = (cross.z - here.z) / step;
        const zz = (ahead.z - here.z) / step;
        const compression = 1 - ((1 + xx) * (1 + zz) - xz * zx);
        if (compression < .46 || ahead.y > here.y + .16) continue;
        const gx = x + here.x;
        const gz = pz + here.z;
        for (let i = 0; i < 9; i++) {
          const mist = i < 4;
          const alongCrest = (random() - .5) * 2.5;
          emit(gx + alongCrest, here.y + .12 + .22 * random(), gz + .35 * alongCrest,
            -2.3 + 2.3 * random(), 1.05 + 2.45 * random(), 1.5 + 3.6 * random(),
            mist ? .78 + 1.12 * random() : .075 + .16 * random(), .36 + .63 * random());
        }
      }

      for (let i = 0; i < capacity; i++) {
        if (remaining[i] <= 0) continue;
        const p = 3 * i;
        const a = 2 * i;
        remaining[i] = Math.max(0, remaining[i] - dt);
        const mist = appearances[a] > .35;
        velocity[p] -= dt * (mist ? 1.4 : .65);
        velocity[p + 1] -= dt * (mist ? 4.1 : 9.81);
        velocity[p + 2] += dt * (mist ? 1.9 : .85);
        positions[p] += dt * velocity[p];
        positions[p + 1] += dt * velocity[p + 1];
        positions[p + 2] += dt * velocity[p + 2];
        if (mist) appearances[a] += dt * .68;
        const progress = remaining[i] / lifetime[i];
        appearances[a + 1] = Math.min(1, (1 - progress) * 9)
          * THREE.MathUtils.smoothstep(progress, 0, .58) * (mist ? .37 : .88);
      }
      position.needsUpdate = true;
      appearance.needsUpdate = true;
    },
  };
}
