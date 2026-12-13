import { makeSample, smoothstep } from './spectrum.js';

const capacity = 1300;

export function createSpray(spectrum) {
  const positions = new Float32Array(capacity * 3);
  const appearances = new Float32Array(capacity * 2);
  const velocity = new Float32Array(capacity * 3);
  const lifetime = new Float32Array(capacity);
  const remaining = new Float32Array(capacity);

  let cursor = 0;
  // Stations follow the curved waterline from shoulder to stem, on each side.
  const stations = [-1, 1].flatMap(side => [9, 12, 14.5].map(forward => ({
    side, forward, x: side * 3.97 * (1 - ((forward + 1.1) / 16.45) ** 3.45) ** .88,
    immersion: undefined, lift: 0, carry: 0,
  })));
  let waveCarry = 0;
  let seed = 7823;
  const here = makeSample();
  const ahead = makeSample();
  const cross = makeSample();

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
    collect(eye, view, focal, textures) {
      /** @type {(import('@realityfork/terra/render').TerraSprite3D & { depth: number })[]} */
      const sprites = [];
      for (let i = 0; i < capacity; i++) {
        if (remaining[i] <= 0 || appearances[2*i+1] <= 0) continue;
        const p = 3*i, dx=positions[p]-eye[0], dy=positions[p+1]-eye[1], dz=positions[p+2]-eye[2];
        const depth=-(dx*view[2]+dy*view[6]+dz*view[10]);
        if (depth < .3) continue;
        const diameter=appearances[2*i];
        const pixels=Math.min(33,diameter*focal/depth*.5);
        if (pixels < .6) continue;
        const mist=diameter>.35;
        sprites.push({ depth, position:[positions[p],positions[p+1],positions[p+2]], size:[pixels,pixels],
          texture:mist ? textures[0] : textures[1], tint:[1,1,1,appearances[2*i+1]] });
      }
      return sprites.sort((a,b)=>b.depth-a.depth);
    },
    update(dt, sea, ship, eye) {
      if (dt <= 0) return;
      const z = ship.position.z;
      for (const station of stations) {
        const pz = z + station.forward;
        const water = spectrum.waterHeight(station.x, pz);
        const hullHeight = ship.position.y - station.forward * Math.sin(ship.rotation.x)
          + station.x * Math.sin(ship.rotation.z);
        const immersion = water - hullHeight;
        const rise = station.immersion === undefined ? 0 : (immersion - station.immersion) / dt;
        station.immersion = immersion;
        const strike = smoothstep(rise, .14, 1.85) * smoothstep(immersion, -.55, .45);
        station.lift += (strike - station.lift) * (1 - Math.exp(-dt * (strike > station.lift ? 12 : 5)));
        station.carry += 62 * dt * station.lift;
        while (station.carry >= 1) {
          station.carry--;
          const outward = 1.3 + station.lift * 2.4 + random();
          const mist = station.lift > .56 && random() < .13;
          const dx = station.side * (.12 + random() * .42);
          const dz = (random() - .5) * 2.3;
          emit(station.x + dx, spectrum.waterHeight(station.x + dx, pz + dz) + .04, pz + dz,
            station.side * outward, .55 + station.lift * (1.2 + random() * 1.45), .3 + random() * 1.6,
            mist ? .36 + random() * .24 : .06 + .13 * random(), .22 + station.lift * .25 + random() * .12);
        }
      }

      waveCarry += dt * 240 * smoothstep(sea, .62, 1.36);
      while (waveCarry >= 1) {
        waveCarry--;
        const x = eye[0] * .42 + (random() - .5) * 128;
        const pz = z + (eye[2] - z) * .42 + (random() - .5) * 132;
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
        for (let i = 0; i < 3; i++) {
          const mist = i === 0;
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
          * smoothstep(progress, 0, .58) * (mist ? .19 : .60);
      }
    },
  };
}
