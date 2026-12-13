import { SkinMesh, type Influence, type Vec3 } from './geometry.ts';

export const motions = [
  { name: 'Idle', duration: 2.6 },
  { name: 'Walk', duration: 1.2 },
  { name: 'Run', duration: 0.72 },
] as const;

type Quat = readonly [number, number, number, number];
type Path = 'translation' | 'rotation';
const TAU = Math.PI * 2;
const legLength = 0.46;
const hipHeight = 1.18;
const ankleHeight = hipHeight - 2 * legLength;
const shoulderHeight = 1.78;
const elbowHeight = 1.45;
const wristHeight = 1.15;

function rotation(x: number, y: number, z: number): Quat {
  const a = x * 0.5, b = y * 0.5, c = z * 0.5;
  const ax = Math.sin(a), ay = Math.sin(b), az = Math.sin(c);
  const w = Math.cos(a), v = Math.cos(b), u = Math.cos(c);
  return [ax * v * u + w * ay * az, w * ay * u - ax * v * az, w * v * az + ax * ay * u, w * v * u - ax * ay * az];
}

function smoothstep(min: number, max: number, value: number) {
  const x = Math.max(0, Math.min(1, (value - min) / (max - min)));
  return x * x * (3 - 2 * x);
}

interface Joint {
  name: string;
  translation: Vec3;
  origin: Vec3;
  children: number[];
}

export function createRunner(deckImage?: Uint8Array) {
  const joints: Joint[] = [];
  function joint(name: string, origin: Vec3, parent?: number) {
    const index = joints.length;
    const base = parent === undefined ? [0, 0, 0] : joints[parent]!.origin;
    const translation: Vec3 = [origin[0] - base[0]!, origin[1] - base[1]!, origin[2] - base[2]!];
    joints.push({ name, translation, origin, children: [] });
    if (parent !== undefined) joints[parent]!.children.push(index + 1);
    return index;
  }

  const stage = joint('Stage', [0, 0, 0]);
  const hips = joint('Hips', [0, hipHeight, 0], stage);
  const spine = joint('Spine', [0, 1.4, 0], hips);
  const head = joint('Head', [0, 1.98, 0], spine);
  const sides = [-1, 1].map(direction => {
    const label = direction < 0 ? 'Right' : 'Left';
    const legX = direction * 0.19, armX = direction * 0.43;
    const thigh = joint(label + ' hip', [legX, hipHeight, 0], hips);
    const shin = joint(label + ' knee', [legX, hipHeight - legLength, 0], thigh);
    const foot = joint(label + ' ankle', [legX, ankleHeight, 0], shin);
    const upper = joint(label + ' shoulder', [armX, shoulderHeight, 0], spine);
    const forearm = joint(label + ' elbow', [armX, elbowHeight, 0], upper);
    const hand = joint(label + ' wrist', [armX, wristHeight, 0], forearm);
    return { direction, legX, armX, thigh, shin, foot, upper, forearm, hand };
  });

  const surfaces = [
    { name: 'Porcelain shell', color: [0.81, 0.78, 0.66], metal: 0.08, roughness: 0.33 },
    { name: 'Vermilion enamel', color: [0.75, 0.13, 0.035], metal: 0.18, roughness: 0.34 },
    { name: 'Graphite composite', color: [0.033, 0.050, 0.056], metal: 0.1, roughness: 0.55 },
    { name: 'Visor glass', color: [0.022, 0.062, 0.072], metal: 0.24, roughness: 0.21 },
    { name: 'Status LEDs', color: [0.072, 0.38, 0.30], metal: 0, roughness: 0.36, emission: [0.11, 0.84, 0.62] },
    { name: 'Station top', color: [0.19, 0.24, 0.22], metal: 0.22, roughness: 0.53 },
    { name: 'Lane markings', color: [0.46, 0.58, 0.51], metal: 0, roughness: 0.6 },
  ].map(surface => ({ ...surface, mesh: new SkinMesh() }));
  const [shell, orange, graphite, visor, led, deck, paint] = surfaces.map(surface => surface.mesh) as
    [SkinMesh, SkinMesh, SkinMesh, SkinMesh, SkinMesh, SkinMesh, SkinMesh];

  const fixed = (j: number) => (): Influence => [j, j, 0];
  graphite.tube(0, 0, [[-0.23, 1.13, 1.13], [-0.21, 1.20, 1.20], [-0.13, 1.226, 1.226], [-0.051, 1.226, 1.226]], fixed(stage), 64);
  deck.tube(0, 0, [[-0.065, 1.223, 1.223], [-0.051, 1.23, 1.23], [-0.031, 1.224, 1.224], [-0.006, 1.18, 1.18]], fixed(stage), 64);
  for (const x of [-0.82, 0.82]) for (const z of [-0.52, -0.22, 0.08, 0.38]) {
    paint.box([x, -0.005, z], [0.014, 0.001, 0.084], 0.0006, stage);
  }
  for (const x of [-0.18, 0, 0.18]) led.box([x, -0.125, 1.23 - x * x * 0.43], [0.044, 0.010, 0.008], 0.005, stage);

  graphite.box([0, 1.27, 0], [0.30, 0.18, 0.20], 0.08, hips);
  shell.box([0, 1.32, 0.035], [0.275, 0.12, 0.203], 0.059, hips);
  orange.box([0, 1.35, 0.235], [0.11, 0.056, 0.021], 0.014, hips);
  orange.box([0, 1.65, -0.01], [0.32, 0.25, 0.218], 0.10, spine);
  shell.box([0, 1.68, 0.155], [0.296, 0.214, 0.12], 0.083, spine);
  visor.box([0, 1.70, 0.272], [0.15, 0.08, 0.017], 0.014, spine);
  led.box([-0.057, 1.70, 0.290], [0.052, 0.011, 0.004], 0.002, spine);
  led.box([0.070, 1.70, 0.290], [0.022, 0.011, 0.004], 0.002, spine);
  graphite.box([0, 1.64, -0.248], [0.245, 0.22, 0.112], 0.056, spine);
  orange.box([0, 1.66, -0.34], [0.165, 0.175, 0.05], 0.032, spine);
  for (const x of [-0.20, 0.20]) {
    shell.box([x, 1.56, -0.25], [0.066, 0.165, 0.106], 0.044, spine);
    led.box([x, 1.61, -0.356], [0.022, 0.039, 0.005], 0.003, spine);
  }

  graphite.ellipsoid([0, 1.961, 0], [0.146, 0.10, 0.132], head);
  orange.box([0, 2.16, -0.033], [0.315, 0.236, 0.235], 0.104, head);
  shell.box([0, 2.194, 0.012], [0.318, 0.233, 0.243], 0.109, head);
  visor.box([0, 2.169, 0.205], [0.266, 0.142, 0.091], 0.076, head);
  for (const d of [-1, 1]) {
    const x = 0.095 * d;
    led.box([x, 2.176, 0.295], [0.042, 0.029, 0.009], 0.008, head);
    shell.box([x, 2.193, 0.304], [0.022, 0.005, 0.003], 0.002, head);
    graphite.ellipsoid([d * 0.285, 2.15, -0.029], [0.064, 0.108, 0.109], head);
    orange.ellipsoid([d * 0.325, 2.15, -0.029], [0.037, 0.082, 0.082], head);
  }
  graphite.box([-0.20, 2.44, -0.10], [0.013, 0.094, 0.013], 0.006, head);
  led.ellipsoid([-0.20, 2.534, -0.10], [0.025, 0.024, 0.025], head);

  for (const { armX, legX, thigh, shin, foot, upper, forearm, hand } of sides) {
    const kneeHeight = hipHeight - legLength;
    graphite.tube(legX, 0, [
      [0.30, 0.099, 0.099], [0.44, 0.112, 0.103], [0.59, 0.111, 0.108],
      [0.65, 0.108, 0.115], [0.71, 0.109, 0.112], [0.77, 0.114, 0.112],
      [0.84, 0.119, 0.119], [1.05, 0.151, 0.141], [1.17, 0.142, 0.138],
    ], y => [thigh, shin, 1 - smoothstep(kneeHeight - 0.10, kneeHeight + 0.10, y)]);
    orange.box([legX, 0.97, 0.093], [0.128, 0.171, 0.088], 0.063, thigh);
    shell.box([legX, 0.69, 0.100], [0.104, 0.103, 0.061], 0.046, shin);
    orange.box([legX, 0.458, 0.099], [0.104, 0.17, 0.061], 0.045, shin);
    led.box([legX, 0.455, 0.162], [0.024, 0.070, 0.006], 0.004, shin);
    graphite.box([legX, 0.058, 0.081], [0.147, 0.053, 0.237], 0.036, foot);
    shell.box([legX, 0.134, 0.086], [0.137, 0.079, 0.210], 0.058, foot);
    orange.box([legX, 0.178, -0.041], [0.115, 0.103, 0.104], 0.046, foot);

    graphite.tube(armX, 0, [
      [1.16, 0.074, 0.080], [1.25, 0.084, 0.092], [1.36, 0.078, 0.083], [1.41, 0.078, 0.081],
      [1.45, 0.086, 0.088], [1.49, 0.088, 0.090], [1.54, 0.09, 0.092], [1.68, 0.105, 0.108], [1.79, 0.111, 0.110],
    ], y => [upper, forearm, 1 - smoothstep(elbowHeight - 0.08, elbowHeight + 0.08, y)]);
    shell.ellipsoid([armX, 1.746, 0.008], [0.145, 0.121, 0.135], upper);
    orange.box([armX, 1.313, 0.035], [0.093, 0.110, 0.104], 0.049, forearm);
    led.box([armX, 1.30, 0.141], [0.031, 0.035, 0.006], 0.004, forearm);
    graphite.box([armX, 1.075, 0.016], [0.083, 0.097, 0.075], 0.036, hand);
    shell.box([armX, 1.084, 0.065], [0.073, 0.066, 0.045], 0.032, hand);
  }

  const chunks: Uint8Array[] = [];
  const accessors: object[] = [];
  const bufferViews: object[] = [];
  let byteLength = 0;
  function appendBufferView(bytes: Uint8Array, target?: number) {
    const offset = Math.ceil(byteLength / 4) * 4;
    if (offset > byteLength) chunks.push(new Uint8Array(offset - byteLength));
    chunks.push(bytes);
    byteLength = offset + bytes.length;
    return bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: bytes.length, ...(target ? { target } : {}) }) - 1;
  }

  function accessor(values: Float32Array | Uint16Array | Uint32Array,
    type: string, count: number, limits = {}, target?: number) {
    const bufferView = appendBufferView(new Uint8Array(values.buffer, values.byteOffset, values.byteLength), target);
    const componentType = values instanceof Float32Array ? 5126 : values instanceof Uint16Array ? 5123 : 5125;
    return accessors.push({ bufferView, componentType, count, type, ...limits }) - 1;
  }

  const primitives = surfaces.map(({ mesh }, material) => {
    const positions = new Float32Array(mesh.positions);
    const count = positions.length / 3;
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    const uv = new Float32Array(count * 2);
    const tangents = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) {
      for (let axis = 0; axis < 3; axis++) {
        const value = positions[i * 3 + axis]!;
        min[axis] = Math.min(min[axis]!, value);
        max[axis] = Math.max(max[axis]!, value);
      }
      const [x, y, z] = mesh.normals.slice(i * 3, i * 3 + 3) as [number, number, number];
      const tangent: Vec3 = Math.abs(y) > 0.8 ? [0, -z, y] : [z, 0, -x];
      const length = Math.hypot(...tangent);
      tangents.set([tangent[0] / length, tangent[1] / length, tangent[2] / length, 1], i * 4);
      uv.set([(positions[i * 3]! + 1.3) / 2.6, (positions[i * 3 + 2]! + 1.3) / 2.6], i * 2);
    }
    return {
      material,
      attributes: {
        POSITION: accessor(positions, 'VEC3', count, { min, max }, 34962),
        NORMAL: accessor(new Float32Array(mesh.normals), 'VEC3', count, {}, 34962),
        TANGENT: accessor(tangents, 'VEC4', count, {}, 34962),
        TEXCOORD_0: accessor(uv, 'VEC2', count, {}, 34962),
        JOINTS_0: accessor(new Uint16Array(mesh.joints), 'VEC4', count, {}, 34962),
        WEIGHTS_0: accessor(new Float32Array(mesh.weights), 'VEC4', count, {}, 34962),
      },
      indices: accessor(new Uint32Array(mesh.indices), 'SCALAR', mesh.indices.length, {}, 34963),
    };
  });
  const inverseBinds = new Float32Array(joints.length * 16);
  for (const [index, { origin }] of joints.entries()) {
    inverseBinds.set([1,0,0,0, 0,1,0,0, 0,0,1,0, -origin[0],-origin[1],-origin[2],1], index * 16);
  }

  const animations = motions.map(({ name, duration }, motion) => {
    const intervals = 48;
    const times = Float32Array.from({ length: intervals + 1 }, (_, i) => i * duration / intervals);
    const input = accessor(times, 'SCALAR', times.length, { min: [0], max: [times[intervals]] });
    const tracks = new Map<string, { node: number; path: Path; values: number[] }>();
    function key(j: number, path: Path, value: Vec3 | Quat) {
      const id = j + '/' + path;
      const track = tracks.get(id) ?? { node: j + 1, path, values: [] };
      track.values.push(...value);
      tracks.set(id, track);
    }
    for (let i = 0; i <= intervals; i++) {
      const p = (i % intervals) / intervals;
      const cycle = TAU * p;
      const idle = motion === 0, run = motion === 2;
      const stride = idle ? 0 : run ? 0.435 : 0.33;
      const contact = run ? 0.41 : 0.60;
      // Spread the rise and fall over the step, with the crest between takeoff and landing.
      const rootY = idle ? 1.173 + 0.006 * Math.cos(cycle)
        : run ? 1.035 + 0.035 * Math.cos(2 * cycle + TAU * (0.5 - contact))
        : 1.075 + 0.022 * Math.cos(2 * cycle);
      key(hips, 'translation', [idle ? 0.012 * Math.sin(cycle) : 0.022 * Math.sin(cycle), rootY, 0]);
      key(spine, 'rotation', rotation(idle ? 0.01 * Math.sin(cycle) : run ? 0.25 : 0.105,
        (idle ? 0.022 : run ? 0.16 : 0.12) * Math.sin(cycle), 0.024 * Math.sin(cycle)));
      key(head, 'rotation', rotation(run ? -0.10 : -0.026, (idle ? 0.15 : 0.058) * Math.sin(cycle + 0.4), -0.046 * Math.sin(cycle)));

      for (const [index, side] of sides.entries()) {
        const swingPhase = (p + index * 0.5) % 1;
        const sweep = Math.cos(TAU * swingPhase);
        const inContact = swingPhase < contact;
        const swing = inContact ? 0 : (swingPhase - contact) / (1 - contact);
        const targetZ = stride * (inContact ? 1 - 2 * swingPhase / contact : -Math.cos(Math.PI * swing));
        const clearance = Math.sin(Math.PI * swing);
        const targetY = ankleHeight + (idle ? 0 : run ? 0.27 * clearance * clearance : 0.17 * clearance);
        const down = rootY - targetY;
        const length = Math.min(2 * legLength - 0.0001, Math.hypot(down, targetZ));
        const knee = 2 * Math.acos(length / (2 * legLength));
        const hip = Math.atan2(-targetZ, down) - knee * 0.5;
        key(side.thigh, 'rotation', rotation(hip, 0, 0));
        key(side.shin, 'rotation', rotation(knee, 0, 0));
        const toePitch = Math.sin(TAU * swing) * (run ? 0.32 * clearance : 0.19);
        key(side.foot, 'rotation', rotation(-hip - knee + toePitch, 0, 0));
        const arms = idle ? 0.04 : run ? 0.78 : 0.43;
        key(side.upper, 'rotation', rotation(sweep * arms, -0.034 * side.direction, side.direction * (idle ? 0.17 : 0.12)));
        key(side.forearm, 'rotation', rotation(idle ? -0.12 : run ? -1.20 - 0.16 * sweep : -0.43 - 0.15 * sweep, 0, 0));
        key(side.hand, 'rotation', rotation(0.10 * sweep, 0, 0));
      }
    }
    const samplers = [...tracks.values()].map(({ path, values }) => ({
      input, output: accessor(new Float32Array(values), path === 'rotation' ? 'VEC4' : 'VEC3', times.length),
      interpolation: 'LINEAR',
    }));
    const channels = [...tracks.values()].map(({ node, path }, sampler) => ({ sampler, target: { node, path } }));
    return { name, samplers, channels };
  });

  const inverseBindMatrices = accessor(inverseBinds, 'MAT4', joints.length);
  const deckImageView = deckImage && appendBufferView(deckImage);
  const document = {
    asset: { version: '2.0', generator: 'Terra Demos / Relay Runner' },
    scene: 0,
    scenes: [{ nodes: [0, 1] }],
    nodes: [{ mesh: 0, skin: 0, name: 'Relay Runner' }, ...joints.map(({ name, translation, children }) => ({
      name, translation, ...(children.length ? { children } : {}),
    }))],
    skins: [{ joints: joints.map((_, index) => index + 1), skeleton: 1, inverseBindMatrices }],
    meshes: [{ primitives }],
    materials: surfaces.map(({ name, color, metal, roughness, emission, mesh }) => ({
      name,
      pbrMetallicRoughness: {
        baseColorFactor: [...color, 1], metallicFactor: metal, roughnessFactor: roughness,
        ...(mesh === deck && deckImage ? { baseColorTexture: { index: 0 } } : {}),
      },
      ...(emission ? { emissiveFactor: emission } : {}),
    })),
    ...(deckImage ? {
      images: [{ bufferView: deckImageView, mimeType: 'image/png' }],
      textures: [{ source: 0 }],
    } : {}),
    animations, accessors, bufferViews, buffers: [{ byteLength }],
  };
  return { bytes: packGlb(document, chunks, byteLength), jointCount: joints.length, triangleCount: primitives.reduce(
    (sum, _, index) => sum + surfaces[index]!.mesh.indices.length / 3, 0,
  ) };
}

function packGlb(document: object, chunks: readonly Uint8Array[], binarySize: number) {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonPadded = Math.ceil(json.length / 4) * 4;
  const binaryPadded = Math.ceil(binarySize / 4) * 4;
  const bytes = new Uint8Array(28 + jsonPadded + binaryPadded);
  const header = new DataView(bytes.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, bytes.length, true);
  header.setUint32(12, jsonPadded, true);
  header.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonPadded);
  bytes.set(json, 20);
  header.setUint32(20 + jsonPadded, binaryPadded, true);
  header.setUint32(24 + jsonPadded, 0x004e4942, true);
  let offset = 28 + jsonPadded;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}
