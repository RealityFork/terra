import type { TerraProgrammaticMesh } from '../renderer/static/static-renderer-programmatic-scene.ts';

type Point = readonly [number, number, number];

function size(value: number, name: string): number {
  if (!Number.isFinite(Math.fround(value)) || Math.fround(value * .5) <= 0) {
    throw new RangeError('Terra primitive ' + name + ' must be positive and representable as Float32');
  }
  return value;
}

function cross(a: Point, b: Point): Point {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function createFaces(faces: readonly {
  readonly center: Point; readonly normal: Point; readonly tangent: Point;
  readonly halfWidth: number; readonly halfHeight: number;
}[]): TerraProgrammaticMesh {
  const positions = new Float32Array(faces.length * 12);
  const normals = new Float32Array(faces.length * 12);
  const tangents = new Float32Array(faces.length * 16);
  const texcoords = new Float32Array(faces.length * 8);
  const indices = new Uint32Array(faces.length * 6);
  const corners = [[0, 0], [0, 1], [1, 1], [1, 0]] as const;
  for (const [i, face] of faces.entries()) {
    const { center, normal, tangent, halfWidth, halfHeight } = face;
    // Using tangent × normal as the +V axis gives outward-wound triangles.
    const vAxis = cross(tangent, normal);
    for (const [j, uv] of corners.entries()) {
      const vertex = i * 4 + j;
      const u = (2 * uv[0] - 1) * halfWidth, v = (2 * uv[1] - 1) * halfHeight;
      positions.set(center.map((value, axis) => value + tangent[axis]! * u + vAxis[axis]! * v), vertex * 3);
      normals.set(normal, vertex * 3);
      tangents.set([...tangent, -1], vertex * 4);
      texcoords.set(uv, vertex * 2);
    }
    const start = i * 4;
    indices.set([start, start + 1, start + 2, start, start + 2, start + 3], i * 6);
  }
  return { positions, normals, texcoords, tangents, indices };
}

/** A plane centered at the origin in XZ, facing +Y, with one UV chart. */
export function createTerraPlane({ width = 1, depth = 1 }: { readonly width?: number; readonly depth?: number } = {}): TerraProgrammaticMesh {
  return createFaces([{
    center: [0, 0, 0], normal: [0, 1, 0], tangent: [1, 0, 0],
    halfWidth: size(width, 'width') / 2, halfHeight: size(depth, 'depth') / 2,
  }]);
}

/** A centered box with sharp normals and a separate UV chart on each face. */
export function createTerraBox({ width = 1, height = 1, depth = 1 }:
  { readonly width?: number; readonly height?: number; readonly depth?: number } = {}): TerraProgrammaticMesh {
  const x = size(width, 'width') / 2, y = size(height, 'height') / 2, z = size(depth, 'depth') / 2;
  return createFaces([
    { center: [x, 0, 0], normal: [1, 0, 0], tangent: [0, 0, -1], halfWidth: z, halfHeight: y },
    { center: [-x, 0, 0], normal: [-1, 0, 0], tangent: [0, 0, 1], halfWidth: z, halfHeight: y },
    { center: [0, y, 0], normal: [0, 1, 0], tangent: [1, 0, 0], halfWidth: x, halfHeight: z },
    { center: [0, -y, 0], normal: [0, -1, 0], tangent: [1, 0, 0], halfWidth: x, halfHeight: z },
    { center: [0, 0, z], normal: [0, 0, 1], tangent: [1, 0, 0], halfWidth: x, halfHeight: y },
    { center: [0, 0, -z], normal: [0, 0, -1], tangent: [-1, 0, 0], halfWidth: x, halfHeight: y },
  ]);
}

/** A centered UV sphere with smooth normals, a split UV seam and no degenerate pole triangles. */
export function createTerraSphere({ radius = .5, segments = 32, rings = 16 }:
  { readonly radius?: number; readonly segments?: number; readonly rings?: number } = {}): TerraProgrammaticMesh {
  size(radius, 'radius');
  if (!Number.isInteger(segments) || segments < 3 || segments > 256 ||
      !Number.isInteger(rings) || rings < 2 || rings > 128) {
    throw new RangeError('Terra sphere requires 3–256 segments and 2–128 rings');
  }
  const columns = segments + 1, count = columns * (rings + 1);
  const positions = new Float32Array(count * 3), normals = new Float32Array(count * 3);
  const texcoords = new Float32Array(count * 2), tangents = new Float32Array(count * 4);
  const indices = new Uint32Array(6 * segments * (rings - 1));
  let cursor = 0;
  for (let row = 0; row <= rings; row++) {
    const v = row / rings, theta = Math.PI * v;
    const radial = row === 0 || row === rings ? 0 : Math.sin(theta);
    const y = Math.cos(theta);
    for (let column = 0; column <= segments; column++) {
      const u = column / segments, phi = column === segments ? 0 : 2 * Math.PI * u;
      const cos = Math.cos(phi), sin = Math.sin(phi), vertex = row * columns + column;
      const x = radial * cos, z = radial * sin;
      positions.set([radius * x, radius * y, radius * z], vertex * 3);
      normals.set([x, y, z], vertex * 3);
      texcoords.set([u, v], vertex * 2);
      tangents.set([-sin, 0, cos, 1], vertex * 4);
      if (row === rings || column === segments) continue;
      const a = vertex, b = vertex + columns, c = b + 1, d = a + 1;
      if (row > 0) { indices.set([a, d, c], cursor); cursor += 3; }
      if (row < rings - 1) { indices.set([a, c, b], cursor); cursor += 3; }
    }
  }
  return { positions, normals, texcoords, tangents, indices };
}
