import type { TerraProgrammaticMesh, TerraProgrammaticTexture } from '@realityfork/terra/render';
import type { Vec3 } from './stage';

const { sin, cos, exp, PI } = Math;
const tau = PI * 2;

// Build row constants once. The sample writes encoded color straight into the upload buffer.
function texture(
  width: number, height: number,
  row: (v: number) => (u: number, pixels: Uint8ClampedArray, index: number) => void,
): TerraProgrammaticTexture {
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const paint = row((y + 0.5) / height);
    for (let x = 0; x < width; x++) {
      const i = 4 * (y * width + x);
      paint((x + 0.5) / width, pixels, i);
      pixels[i + 3] = 255;
    }
  }
  return { width, height, pixels, wrapU: 'repeat', wrapV: 'clamp-to-edge' };
}

// The same winding channels erode the surface and guide its emissive map.
function channel(a: number, r: number) {
  return 4 * a + 0.83 * sin(r * 1.8 + a * 2) + 0.3 * sin(r * 4.1 + a)
    + 0.13 * cos(r * 8.7 + 7 * a) + 0.06 * sin(r * 18 + 11 * a);
}
function range(a: number, r: number) {
  const ridge = sin(a * 18 + r * 2) * 0.12 + cos(a * 41 - r) * 0.07 + 0.05 * sin(a * 76 + 4 * r);
  const shore = 0.28 * cos(a * 4 + 0.5) + 0.22 * sin(a * 7 - r * 0.5);
  const cliff = Math.max(0, 1 - Math.abs(sin(channel(a, r))) * 3);
  const height = 4.1 * exp(-0.2 * Math.max(0, r - 0.32) ** 1.6) - 2.35;
  const bowl = 0.51 * Math.min(1, Math.max(0, 3.5 * (0.8 - r)));
  return height - bowl + Math.min(1, r) * (ridge + shore * Math.min(1, r / 3) - cliff * 0.13);
}

// A UV chart around the crater. Duplicate the seam so lava never interpolates across the cone.
function terrain() {
  const segments = 320, rings = 160;
  const positions = [], normals = [], texcoords = [], indices = [];
  for (let j = 0; j <= rings; j++) {
    const r = 0.01 + j * 12 / rings;
    for (let i = 0; i <= segments; i++) {
      const a = i * tau / segments;
      positions.push(r * sin(a), range(a, r), r * cos(a));
      const slope = (range(a, r + 0.03) - range(a, r - 0.03)) / 0.06;
      const side = (range(a + 0.01, r) - range(a - 0.01, r)) / (0.02 * r);
      const n = Math.hypot(slope, side, 1);
      normals.push((-slope * sin(a) - side * cos(a)) / n, 1 / n, (-slope * cos(a) + side * sin(a)) / n);
      texcoords.push(i / segments, j / rings);
      if (i && j) {
        const d = j * (segments + 1) + i, a = d - segments - 2;
        indices.push(a, d, a + 1, a, d - 1, d);
      }
    }
  }
  return {
    positions: new Float32Array(positions), normals: new Float32Array(normals),
    indices: new Uint32Array(indices), texcoords: new Float32Array(texcoords),
  } satisfies TerraProgrammaticMesh;
}

export function generateLandscape() {
  let seed = 41;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const lava = texture(1024, 512, v => {
    const r = 12 * v;
    return (u, pixels, i) => {
      const a = u * tau;
      const vein = Math.abs(sin(channel(a, r)));
      const width = (0.1 + 0.049 * sin(6 * r + 3 * a) + random() * 0.063) / (1 + r * 0.23);
      const heat = Math.max(0, 1 - Math.max(0, r - 5.2 + sin(3 * a)) * 0.64);
      const glow = heat * (r < 0.65 ? 1 : exp(-vein / width));
      pixels[i] = glow * 610;
      pixels[i + 1] = glow * 132;
      pixels[i + 2] = glow * glow * 33;
    };
  });
  const basalt = texture(512, 512, v => {
    const r = 12 * v;
    return (u, pixels, i) => {
      const a = u * tau;
      const grit = 42 + random() * 36 + sin(a * 60 - r * 3) * 9 + sin(r * 14 + 5 * a) * 7;
      pixels[i] = grit;
      pixels[i + 1] = grit * 0.82;
      pixels[i + 2] = grit * 1.18;
    };
  });
  const dusk = texture(2048, 1024, v => {
    const altitude = cos(PI * v), drift = 6 * cos(40 * v);
    return (u, pixels, i) => {
      const wisp = 0.014 * sin(25 * u + drift) + 0.008 * sin(95 * u + 260 * v);
      const haze = exp(-6.3 * Math.abs(altitude + wisp - 0.035));
      const star = altitude > 0.11 && random() < 0.0007 ? 176 : 0;
      pixels[i] = 14 + 252 * haze + star;
      pixels[i + 1] = 15 + 94 * haze + star;
      pixels[i + 2] = 43 + 89 * Math.sqrt(haze) + star;
    };
  });
  const particles = Array.from({ length: 720 }, () => ({
    phase: random(), angle: random() * tau,
    height: 0.5 + random() ** 3 * 2.9, reach: 0.38 + random() ** 2 * 1.65,
  }));
  // Solve the channel centre lines once. Interpolate the hot fragments on those paths.
  const paths = Array.from({ length: 8 }, (_, i) =>
    Array.from({ length: 121 }, (_, j): Vec3 => {
      const r = 0.65 + j * 0.04;
      let a = i * PI / 4 - 0.5, b = a + 1;
      for (let k = 0; k < 10; k++) {
        const mid = (a + b) / 2;
        if (channel(mid, r) < i * PI) a = mid;
        else b = mid;
      }
      return [r * sin(a), range(a, r) + 0.04, r * cos(a)];
    }));
  return { mesh: terrain(), lava, basalt, dusk, particles, paths };
}
export type Landscape = ReturnType<typeof generateLandscape>;
