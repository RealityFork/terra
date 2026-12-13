import { createTerraSphere, Node } from '@realityfork/terra/render';
import { petalMaps, petalMesh } from './petal';
import { garden } from './garden';
import type { Group, Scene, Vec3 } from './stage';

const { sin, cos, PI, sqrt } = Math;
const goldenAngle = PI * (3 - sqrt(5));
const smooth = (n: number) => {
  const x = Math.max(0, Math.min(1,n));
  return x*x*(3-2*x);
};

export function createScene(): Scene {
  const mesh = petalMesh(), textures = petalMaps();
  const colors = [
    [1,.62,.15], [1,.29,.12], [1,.088,.15], [.93,.026,.19],
    [.53,.014,.21], [.29,.009,.18], [.105,.009,.148], [.037,.009,.088],
  ];
  const groups: Group[] = colors.map((color,i) => ({
    mesh, nodes: [],
    material: {
      baseColorFactor: [...color,1], metallicFactor: .12, roughnessFactor: .36,
      emissiveFactor: [1-i*.083,.32-i*.034,.044+i*.08], textures, doubleSided: true,
    },
  }));
  const petals = Array.from({ length: 180 }, (_,i) => {
    const node = new Node('petal-' + i);
    const r = Math.pow((i+1)/180,.69);
    groups[Math.floor(r * 7.99)]!.nodes.push(node);
    return { node, r, angle: i*goldenAngle };
  });

  const heart = createTerraSphere({ radius: 1, segments: 8, rings: 5 });
  const core = new Node('receptacle');
  const seeds = Array.from({ length: 144 }, (_,i) => new Node('anther-' + i));
  const pollen = Array.from({ length: 1000 }, (_,i) => new Node('pollen-' + i));
  groups.push(
    { mesh: createTerraSphere({ radius: 1, segments: 32, rings: 20 }), nodes: [core],
      material: { baseColorFactor: [.63,.073,.018,1], roughnessFactor: .68, emissiveFactor: [.43,.033,.004] } },
    { mesh: heart, nodes: seeds, material: {
      baseColorFactor: [1,.39,.033,1], roughnessFactor: .34, metallicFactor: .4, emissiveFactor: [1,.31,.024],
    } },
    { mesh: createTerraSphere({ radius: 1, segments: 5, rings: 3 }), nodes: pollen,
      material: { baseColorFactor: [.92,.58,.23,1], emissiveFactor: [1,.68,.26] } },
  );
  let curl = 0, clock = 0, start = 3, open = 1;
  const fire: Vec3 = [9,3,1];
  const action = {
    label: 'Bloom again', status: '', disabled: false,
    run() { start = clock; },
  };
  return {
    control: { label: 'Petal curl', initial: 50, set(value) { curl = (value-50)*.012; } },
    groups, distance: 12.35, yaw: -.38, pitch: 1.03,
    orbit: { minPitch: -.3, minZoom: .4, maxZoom: 2, maxPortraitScale: 2.4 },
    bloom: { threshold: .55, knee: .23, radius: 3, intensity: .96 },
    sky: { fragment: garden, value: () => open },
    action,
    reset() { start = 3; },
    camera(t) {
      const elevation = sin(.28*t);
      return { center: [0,1.16 - (2.73-2.6*curl+.16*elevation)*open,0],
        yaw: t*.092, pitch: .31*elevation-.66*(1-open),
        roll: -.115*cos(t*.33), zoom: 1-.41*(1-open)+.031*elevation };
    },
    lights: [
      [[-.61,.78,-.31],[5.3,3.54,2.52]], [[.14,.36,-1],[3.3,6.2,9.3]],
      [[.52,.25,.64],[1.63,.69,1.31]], [[0,-1,.3],[.82,.38,.84]],
    ],
    extraLights: [{ kind: 'point', light: { position: [0,1.86,0], intensity: fire } }],
    update(t) {
      clock = t;
      const phase = Math.max(0,t-start) % 17;
      const close = smooth(phase/2.6);
      open = 1-close+smooth((phase-2.85)/3.35);
      action.disabled = t >= start && phase < 6.8;
      action.label = action.disabled ? 'Blooming' : 'Bloom again';
      const burst = Math.exp(-((phase-5.8)**2) * 1.1);
      fire[0] = 4+5*open+14*burst;
      fire[1] = fire[0]*.37;
      fire[2] = fire[0]*.069;
      const spin = -.093*t;
      for (const { node, r, angle } of petals) {
        const a = angle + spin;
        const unfurl = 1-close + smooth((phase-2.55-1.6*(1-r))/2.76);
        const fold = 1-unfurl;
        const tilt = (.63-1.01*r + .071*sin(2*t-7*r+angle*.09) + curl) * unfurl
          + (1.38-.12*r + .18*curl)*fold;
        const radius = (.16+1.94*r)*(.51+.49*unfurl);
        const y = .96 - 1.21*r*r - .28*r + .07*sin(a*3+2*t)*r;
        const s = sin(a/2), c = cos(a/2), h = sin(tilt/2), k = cos(tilt/2);
        node.setLocalTRS(radius*cos(a), y, -radius*sin(a),
          s*h,s*k,c*h,c*k,.37+.78*r);
      }
      core.setLocalTRS(0,.61,0,0,0,0,1,.48+.19*open);
      for (let i=0; i<seeds.length; i++) {
        const r = sqrt((i+.5)/seeds.length), a = i*goldenAngle+spin;
        const d = .56*r*(.61+.39*open);
        seeds[i]!.setLocalTRS(d*cos(a),1.42-.35*r*r+.034*sin(3*t+i),-d*sin(a),
          0,0,0,1,.04+.023*r);
      }
      // Six drifting filaments spiral out from the flower as the heart opens.
      for (let i=0; i<480; i++) {
        const f = (i%80)/80;
        const u = (f+t*.125)%1;
        const a = spin + Math.floor(i/80)*PI/3 + 2.92*u + .14*sin(2*t+u*5);
        const d = .42+u*(2.1+4.6*open);
        const y = 1.32 + (1.-open)*1.3 + .49*sin(u*7.4+t) - 1.86*u;
        const width = (.023+.024*burst)*sin(PI*u)*(.4+.6*sin(i*4.8)**2);
        pollen[i]!.setLocalTRS(d*cos(a),y,-d*sin(a),0,0,0,1,.001+width);
      }
      for (let i=480; i<pollen.length; i++) {
        // Stagger the release across the core. The motes drift up and out
        // while their angular speed drops with distance.
        const u = (i*.75487766 + t*(.062+.038*sin(i)) + .19*burst) % 1;
        const a = i*goldenAngle + 1.23*sin(u*2.7+i) + spin;
        const d = .34 + u*(7.1+2.6*cos(i*.73));
        const y = 1.34 + u*(1.9+3.46*sin(i*1.41)) + .37*sin(a+1.76*t)*u;
        const size = .001+.019*(.68+.47*sin(i*4.7+t))*sin(PI*u)*(.58+.42*open+burst);
        pollen[i]!.setLocalTRS(d*cos(a),y,-d*sin(a),0,0,0,1,size);
      }
    },
  };
}
