import type { V3 } from './common.ts';

const radians = Math.PI / 180;
// Representative clear day in Helsinki. The slider uses local time with solar noon at 13:00.
const latitude = 60.17 * radians;
const declination = 8 * radians;
const nightSky: V3 = [0.018, 0.032, 0.071];
const daySky: V3 = [0.23, 0.39, 0.66];
const twilightSky: V3 = [0.48, 0.225, 0.135];
const warmSun: V3 = [2.7, 1.48, 0.76];
const whiteSun: V3 = [2.28, 2.17, 1.97];

function smooth(min: number, max: number, value: number) {
  const t = Math.max(0, Math.min(1, (value - min) / (max - min)));
  return t * t * (3 - 2 * t);
}

function mix(a: V3, b: V3, t: number): V3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

export function cityDaylight(hour: number) {
  const angle = (hour - 13) * 15 * radians;
  const horizontal = Math.cos(declination);
  const elevation = Math.sin(latitude) * Math.sin(declination) + Math.cos(latitude) * horizontal * Math.cos(angle);
  const direction: V3 = [
    -horizontal * Math.sin(angle),
    elevation,
    Math.sin(latitude) * horizontal * Math.cos(angle) - Math.cos(latitude) * Math.sin(declination),
  ];
  const daylight = smooth(-0.13, 0.38, elevation);
  const twilight = smooth(-0.17, 0.06, elevation) * (1 - smooth(0.10, 0.38, elevation));
  const energy = smooth(0, 0.42, elevation);
  const sky = mix(mix(nightSky, daySky, daylight), twilightSky, 0.8 * twilight);
  const radiance = mix([0, 0, 0], mix(warmSun, whiteSun, smooth(0.08, 0.44, elevation)), energy);
  return { sky, exposure: 0.10 + 1.05 * daylight + 0.36 * twilight, sun: { direction, radiance } };
}

export function cityTimeLabel(hour: number): string {
  const minutes = Math.round(hour * 60);
  return String(Math.floor(minutes / 60)).padStart(2, '0') + ':' + String(minutes % 60).padStart(2, '0');
}
