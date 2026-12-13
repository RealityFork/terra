export type Vec3 = readonly [number, number, number];
export type Influence = readonly [joint: number, nextJoint: number, nextWeight: number];
export type Ring = readonly [y: number, radiusX: number, radiusZ: number];

export class SkinMesh {
  readonly positions: number[] = [];
  readonly normals: number[] = [];
  readonly joints: number[] = [];
  readonly weights: number[] = [];
  readonly indices: number[] = [];

  private vertex(position: Vec3, normal: Vec3, influence: Influence): number {
    const index = this.positions.length / 3;
    const [joint, nextJoint, weight] = influence;
    this.positions.push(...position);
    this.normals.push(...normal);
    this.joints.push(joint, nextJoint, 0, 0);
    this.weights.push(1 - weight, weight, 0, 0);
    return index;
  }

  private quad(a: number, b: number, c: number, d: number) {
    this.indices.push(a, b, c, a, c, d);
  }

  box(center: Vec3, halfSize: Vec3, bevel: number, joint: number) {
    const radius = Math.min(bevel, ...halfSize);
    const core = halfSize.map(value => value - radius);
    const coordinates = halfSize.map((half, axis) => {
      const middle = core[axis]!;
      return [-half, -middle - radius * 0.52, -middle, middle, middle + radius * 0.52, half];
    });
    for (let axis = 0; axis < 3; axis++) {
      const u = (axis + 1) % 3;
      const v = (axis + 2) % 3;
      const us = coordinates[u]!;
      const vs = coordinates[v]!;
      for (const face of [1, -1]) {
        const first = this.positions.length / 3;
        for (const y of vs) for (const x of us) {
          const p: [number, number, number] = [0, 0, 0];
          p[axis] = face * halfSize[axis]!;
          p[u] = x;
          p[v] = y;
          const inner = p.map((value, i) => Math.max(-core[i]!, Math.min(core[i]!, value)));
          const dx = p[0] - inner[0]!, dy = p[1] - inner[1]!, dz = p[2] - inner[2]!;
          const length = Math.hypot(dx, dy, dz);
          const n: Vec3 = [dx / length, dy / length, dz / length];
          this.vertex([center[0] + inner[0]! + radius * n[0],
            center[1] + inner[1]! + radius * n[1], center[2] + inner[2]! + radius * n[2]], n, [joint, joint, 0]);
        }
        for (let y = 0; y + 1 < vs.length; y++) for (let x = 0; x + 1 < us.length; x++) {
          const a = first + y * us.length + x;
          const b = a + 1, d = a + us.length, c = d + 1;
          if (face > 0) this.quad(a, b, c, d);
          else this.quad(a, d, c, b);
        }
      }
    }
  }

  ellipsoid(center: Vec3, radii: Vec3, joint: number) {
    const slices = 20, bands = 12;
    const first = this.positions.length / 3;
    for (let band = 0; band <= bands; band++) {
      const latitude = Math.PI * band / bands - Math.PI / 2;
      for (let slice = 0; slice < slices; slice++) {
        const angle = 2 * Math.PI * slice / slices;
        const direction: Vec3 = [Math.cos(angle) * Math.cos(latitude), Math.sin(latitude), Math.sin(angle) * Math.cos(latitude)];
        const nx = direction[0] / radii[0], ny = direction[1] / radii[1], nz = direction[2] / radii[2];
        const length = Math.hypot(nx, ny, nz);
        this.vertex([center[0] + radii[0] * direction[0], center[1] + radii[1] * direction[1],
          center[2] + radii[2] * direction[2]], [nx / length, ny / length, nz / length], [joint, joint, 0]);
      }
    }
    for (let band = 0; band < bands; band++) for (let slice = 0; slice < slices; slice++) {
      const a = first + band * slices + slice;
      const b = first + band * slices + (slice + 1) % slices;
      if (band > 0) this.indices.push(a, a + slices, b);
      if (band + 1 < bands) this.indices.push(a + slices, b + slices, b);
    }
  }

  tube(x: number, z: number, rings: readonly Ring[], influence: (y: number) => Influence, slices = 20) {
    const first = this.positions.length / 3;
    for (const [index, [y, rx, rz]] of rings.entries()) {
      const previous = rings[Math.max(0, index - 1)]!;
      const next = rings[Math.min(rings.length - 1, index + 1)]!;
      for (let slice = 0; slice < slices; slice++) {
        const theta = 2 * Math.PI * slice / slices;
        const c = Math.cos(theta), s = Math.sin(theta);
        const nx = c / rx, nz = s / rz;
        const ny = -(nx * c * (next[1] - previous[1]) + nz * s * (next[2] - previous[2])) / (next[0] - previous[0]);
        const length = Math.hypot(nx, ny, nz);
        this.vertex([x + rx * c, y, z + rz * s], [nx / length, ny / length, nz / length], influence(y));
      }
    }
    for (let ring = 0; ring + 1 < rings.length; ring++) for (let slice = 0; slice < slices; slice++) {
      const a = first + ring * slices + slice;
      const b = first + ring * slices + (slice + 1) % slices;
      this.quad(a, a + slices, b + slices, b);
    }
    for (const end of [0, rings.length - 1]) {
      const [y, rx, rz] = rings[end]!;
      const sign = end === 0 ? -1 : 1;
      const pivot = this.vertex([x, y, z], [0, sign, 0], influence(y));
      for (let slice = 0; slice < slices; slice++) {
        const theta = 2 * Math.PI * slice / slices;
        this.vertex([x + rx * Math.cos(theta), y, z + rz * Math.sin(theta)], [0, sign, 0], influence(y));
      }
      for (let slice = 0; slice < slices; slice++) {
        const a = pivot + 1 + slice, b = pivot + 1 + (slice + 1) % slices;
        this.indices.push(pivot, sign > 0 ? b : a, sign > 0 ? a : b);
      }
    }
  }
}
