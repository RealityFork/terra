import type { SurfaceSample } from './types.ts';

const components = 27;
const missing = 0xffffffff;

// Each pair occupies one exact JS integer for up to 2^26 receivers.
const pairStride = 2 ** 26;

/** Filter only computed irradiance, before half-float encoding and PBR shading. */
export class SurfaceIrradianceFilter {
  private readonly pairs = new Set<number>();

  addTriangles(indices: Uint32Array, receivers: Uint32Array): void {
    const add = (a: number, b: number) => {
      if (a === missing || b === missing || a === b) return;
      if (a >= pairStride || b >= pairStride) throw new RangeError('Too many GI receivers for edge filtering');
      this.pairs.add(Math.min(a,b)*pairStride + Math.max(a,b));
    };
    for (let i = 0; i < indices.length; i += 3) {
      const a = receivers[indices[i]!]!, b = receivers[indices[i+1]!]!, c = receivers[indices[i+2]!]!;
      add(a,b); add(b,c); add(c,a);
    }
  }

  apply(samples: readonly SurfaceSample[], input: Float32Array): Float32Array<ArrayBufferLike> {
    if (input.length !== samples.length*components) throw new RangeError('GI irradiance layout mismatch');
    if (!this.pairs.size) return input;
    const a = new Uint32Array(this.pairs.size), b = new Uint32Array(this.pairs.size);
    const weights = new Float32Array(this.pairs.size);
    const totals = new Float32Array(samples.length);
    let count = 0;
    for (const key of this.pairs) {
      const i = Math.floor(key/pairStride), j = key%pairStride;
      const pi = samples[i]!, pj = samples[j]!;
      if (pi.domainId !== pj.domainId) continue;
      const ni = pi.geometricNormal, nj = pj.geometricNormal;
      const alignment = ni[0]*nj[0] + ni[1]*nj[1] + ni[2]*nj[2];
      if (alignment < .92) continue;
      const dx = pj.position[0]-pi.position[0], dy = pj.position[1]-pi.position[1], dz = pj.position[2]-pi.position[2];
      const distance = Math.hypot(dx,dy,dz);
      if (distance > .86) continue;
      const offPlane = Math.max(Math.abs(ni[0]*dx+ni[1]*dy+ni[2]*dz),Math.abs(nj[0]*dx+nj[1]*dy+nj[2]*dz));
      if (offPlane > .012 + .24*distance) continue;
      const weight = Math.exp(-1.65*distance*distance) * alignment**4;
      a[count] = i; b[count] = j; weights[count++] = weight;
      totals[i]! += weight; totals[j]! += weight;
    }
    if (!count) return input;
    const out = new Float32Array(input.length);
    const scratch = new Float32Array(input.length);
    let read = input, write = out;
    for (let pass = 0; pass < 2; pass++) {
      write.fill(0);
      for (let e = 0; e < count; e++) {
        const start = a[e]!*components, end = b[e]!*components, w = weights[e]!;
        for (let k = 0; k < components; k++) {
          write[start+k]! += w*read[end+k]!;
          write[end+k]! += w*read[start+k]!;
        }
      }
      for (let i = 0; i < samples.length; i++) {
        const total = totals[i]!;
        const from = i*components;
        for (let k = from; k < from+components; k++) {
          write[k] = total > 0 ? .53*read[k]! + .47*write[k]!/total : read[k]!;
        }
      }
      read = write; write = scratch;
    }
    return read;
  }
}
