interface Shot {
  at: number;
  title: string;
  core: readonly [number, number, number];
  lens: number;
  distance: number;
  height: number;
  drive: number;
}

// World-space framing comes from the original The Light scene. The horizontal and vertical
// core coordinates are fractions of half the view at its reference distance.
export const shots: readonly Shot[] = [
  { at: 0, title: 'Тишина перед входом', core: [-.32, -.09, -.22], lens: 35, distance: 1.12, height: .34, drive: .10 },
  { at: 3.195, title: 'Вход низа', core: [.13, .12, -.12], lens: 34, distance: 1.08, height: .30, drive: .38 },
  { at: 12.165, title: 'Разгон', core: [.32, .27, .18], lens: 32, distance: 1.00, height: .28, drive: .48 },
  { at: 24, title: 'Первый проход', core: [-.41, -.18, .13], lens: 30, distance: 1.02, height: .20, drive: .63 },
  { at: 47.952, title: 'Перекличка', core: [.46, -.12, .46], lens: 29, distance: .93, height: .04, drive: .73 },
  { at: 63.957, title: 'Широкий обход', core: [-.38, .28, -.31], lens: 34, distance: 1.10, height: .55, drive: .66 },
  { at: 84.347, title: 'Пауза', core: [.24, .10, -.33], lens: 34, distance: 1.09, height: .48, drive: .10 },
  { at: 87.147, title: 'Ответ баса', core: [-.46, -.12, .22], lens: 30, distance: .97, height: .26, drive: .70 },
  { at: 111.957, title: 'Плотная связка', core: [.34, .16, .42], lens: 28, distance: .91, height: .11, drive: .76 },
  { at: 124.747, title: 'Импульс щита', core: [-.35, -.20, .34], lens: 28, distance: .87, height: .04, drive: .89 },
  { at: 127.744, title: 'Обратный ракурс', core: [.47, .20, -.35], lens: 31, distance: .99, height: .42, drive: .58 },
  { at: 140.139, title: 'Кульминация', core: [-.45, -.21, .51], lens: 26, distance: .91, height: .03, drive: .95 },
  { at: 143.075, title: 'Разрез роя', core: [.49, .27, .40], lens: 34, distance: .96, height: .20, drive: .95 },
  { at: 156, title: 'Разрежение', core: [-.19, .18, -.65], lens: 35, distance: 1.12, height: .62, drive: .09 },
  { at: 163.157, title: 'Финальный проход', core: [.35, -.15, -.46], lens: 33, distance: 1.04, height: .32, drive: .59 },
  { at: 180.375, title: 'Последняя волна', core: [0, .17, -1.35], lens: 35, distance: 1.19, height: .52, drive: .14 },
  { at: 182.4, title: 'Конец', core: [0, .13, -1.80], lens: 35, distance: 1.24, height: .50, drive: 0 },
];

export interface MusicScore {
  duration: number;
  interval: number;
  sub: readonly number[];
  body: readonly number[];
  air: readonly number[];
  accents: readonly (readonly [time: number, strength: number])[];
}

export interface MusicFraming {
  halfWidth: number;
  halfHeight: number;
  centerY: number;
  distance: number;
}

export interface MusicPose {
  readonly position: [number, number, number];
  readonly eye: [number, number, number];
  readonly aim: [number, number, number];
  readonly fov: number;
  readonly light: number;
  readonly spotGain: number;
  readonly shield: number;
  readonly wake: number;
}

const clamp = (x: number) => Math.max(0, Math.min(1, x));
const mix = (a: number, b: number, factor: number) => a * (1 - factor) + b * factor;
const ease = (x: number) => x * x * (3 - 2 * x);

function randomSigned(step: number, channel: number) {
  const value = Math.imul(step + 143, 0x45d9f3b) ^ Math.imul(channel + 17, 0x27d4eb2d);
  const bits = Math.imul(value ^ (value >>> 16), 0x45d9f3b);
  return ((bits ^ (bits >>> 16)) >>> 0) / 0x80000000 - 1;
}

function wander(time: number, channel: number, rate: number) {
  const offset = time * rate + channel * 1.381 + .19 * Math.sin(time * .53 + channel);
  const segment = Math.floor(offset);
  return mix(randomSigned(segment, channel), randomSigned(segment + 1, channel), ease(offset - segment));
}

export function shotAt(time: number): number {
  let index = shots.length - 1;
  while (index > 0 && shots[index]!.at > time) index--;
  return index;
}

function envelope(values: readonly number[], interval: number, time: number): number {
  const frame = Math.max(0, Math.min(values.length - 1, time / interval - .5));
  const slot = Math.floor(frame);
  return mix(values[slot]!, values[Math.min(slot + 1, values.length - 1)]!, frame - slot) / 255;
}

function impulse(score: MusicScore, time: number) {
  const attacks = score.accents;
  let first = 0, end = attacks.length;
  while (first < end) {
    const center = (first + end) >>> 1;
    if (attacks[center]![0] < time - .75) first = center + 1;
    else end = center;
  }
  let power = 0, swing = 0, x = 0, y = 0, z = 0;
  for (let index = first; index < attacks.length; index++) {
    const [at, strength] = attacks[index]!;
    const delta = time - at;
    if (delta < -.10) break;
    const shape = delta < 0 ? ease(clamp(1 + delta / .10)) : ease(clamp(1 - delta / .75));
    const weight = strength * shape;
    power = Math.max(power, weight);
    // Accelerate into each accent, then ease back over a longer interval.
    const cameraPush = delta < .25 ? ease(clamp((delta + .10) / .35)) : ease(clamp((.75 - delta) / .50));
    swing += (index % 2 ? 1 : -1) * strength * cameraPush;
    x += randomSigned(index, 4) * weight;
    y += randomSigned(index, 5) * weight;
    z += randomSigned(index, 6) * weight;
  }
  return { power, swing: Math.max(-1, Math.min(1, swing)), x, y, z };
}

export function sampleMusicPose(score: MusicScore, time: number, frame: MusicFraming): MusicPose {
  const index = shotAt(time);
  const current = shots[index]!, next = shots[index + 1] ?? current;
  const fade = current === next ? 0 : ease(clamp((time - current.at) / (next.at - current.at)));
  const bass = envelope(score.sub, score.interval, time);
  const body = envelope(score.body, score.interval, time);
  const air = envelope(score.air, score.interval, time);
  const hit = impulse(score, time);
  const { power, swing } = hit;
  const drive = mix(current.drive, next.drive, fade);
  const motion = drive * (.42 + .58 * bass);
  const width = Math.min(frame.halfWidth, 6.4);

  // Independent axes and varied impulses keep the core from repeating its path.
  const position: MusicPose['position'] = [
    width * Math.tanh(mix(current.core[0], next.core[0], fade) + .54 * drive * wander(time, 1, .91) + .42 * motion * hit.x),
    frame.centerY + frame.halfHeight * Math.max(-.57, Math.min(.66,
      mix(current.core[1], next.core[1], fade) + .50 * drive * wander(time, 2, 1.17) + .38 * motion * hit.y)),
    mix(current.core[2], next.core[2], fade) + 1.7 * drive * wander(time, 3, .69) + .80 * motion * hit.z,
  ];

  const aspect = frame.halfWidth / frame.halfHeight;
  const followX = mix(.44, .16, clamp((aspect - .45) / .65));
  const aim: MusicPose['aim'] = [position[0] * followX, frame.centerY + (position[1] - frame.centerY) * .22, 0];
  const distance = frame.distance * mix(current.distance, next.distance, fade) - .34 * motion * power;
  const slowOrbit = 16 * Math.sin(2 * Math.PI * time / 54 - .6);
  const swingStrength = ease(clamp((drive - .18) / .62));
  const yaw = (slowOrbit + 22 * swingStrength * swing) * Math.PI / 180;
  const fadeOut = ease(clamp((score.duration - time) / .85));
  return {
    position,
    eye: [aim[0] + Math.sin(yaw) * distance, frame.centerY + mix(current.height, next.height, fade) - .13 * motion * power,
      aim[2] + Math.cos(yaw) * distance],
    aim,
    fov: mix(current.lens, next.lens, fade) - 1.6 * power * motion,
    light: (.50 + body * .53 + power * .49 + .11 * air) * fadeOut,
    spotGain: .60 + .39 * body + .16 * power * motion,
    shield: .82 + .42 * bass + .42 * power * drive,
    wake: 1 + 1.6 * motion + 1.25 * power * drive,
  };
}
