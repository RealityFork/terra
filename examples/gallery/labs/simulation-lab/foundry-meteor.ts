// The cube face basis also defines the radial lookup used by the benchmark's deferred shading.
const cells = 20;
const faces = [
  [[1,0,0], [0,0,-1], [0,1,0]], [[-1,0,0], [0,0,1], [0,1,0]],
  [[0,1,0], [1,0,0], [0,0,-1]], [[0,-1,0], [1,0,0], [0,0,1]],
  [[0,0,1], [1,0,0], [0,1,0]], [[0,0,-1], [-1,0,0], [0,1,0]],
] as const;

export function createFoundryMeteor() {
  let seed = 0x7d91ca2b;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  const craters = Array.from({length: 38}, (_, i) => {
    const y = 1 - 2 * (i + 0.5) / 38;
    const ring = Math.sqrt(1 - y*y), phi = i * 2.39996323 + 0.45 * random();
    const width = (i % 5 === 0 ? 0.43 : 0.19) + 0.12 * random();
    return {x: ring*Math.cos(phi), y, z: ring*Math.sin(phi), width, depth: width*(0.39+0.20*random())};
  });
  const positions: number[] = [], indices: number[] = [], facetNormals: number[] = [];
  for (const [normal, u, v] of faces) {
    const start = positions.length / 3;
    for (let row = 0; row <= cells; row++) {
      for (let col = 0; col <= cells; col++) {
        const s = 2*col/cells-1, t = 2*row/cells-1;
        const px = normal[0]+s*u[0]+t*v[0], py = normal[1]+s*u[1]+t*v[1], pz = normal[2]+s*u[2]+t*v[2];
        const len = Math.hypot(px,py,pz), x = px/len, y = py/len, z = pz/len;
        let radius = 0.94 + 0.09*Math.sin(3*x+4*z+0.4)*Math.cos(3*y-z)
          + 0.05*Math.cos(5*y-3*x+2*z) + 0.017*Math.sin(13*x-6*y)*Math.cos(7*z+5*y);
        for (const c of craters) {
          const dist2 = 2*Math.max(0,1-x*c.x-y*c.y-z*c.z);
          if (dist2 > 1.8*c.width*c.width) continue;
          const d = Math.sqrt(dist2)/c.width, bowl = Math.max(0,1-d*d);
          radius += c.depth*(0.23*Math.exp(-((d-0.98)**2)/0.019) - bowl*bowl);
        }
        positions.push(x*radius,y*radius,z*radius);
      }
    }
    for (let row = 0; row < cells; row++) {
      for (let col = 0; col < cells; col++) {
        const a = start + row*(cells+1) + col, b = a+1, c = a+cells+1, d = c+1;
        indices.push(a,b,d, a,d,c);
      }
    }
  }
  // Normalize the visual envelope to the same radius used by the sphere collision solver.
  let outer = 0;
  for (let i=0; i<positions.length; i+=3) outer=Math.max(outer,Math.hypot(positions[i]!,positions[i+1]!,positions[i+2]!));
  const vertices = Float32Array.from(positions, value => value/outer);
  for (let i=0; i<indices.length; i+=3) {
    const a=indices[i]!*3, b=indices[i+1]!*3, c=indices[i+2]!*3;
    const ux=vertices[b]!-vertices[a]!, uy=vertices[b+1]!-vertices[a+1]!, uz=vertices[b+2]!-vertices[a+2]!;
    const vx=vertices[c]!-vertices[a]!, vy=vertices[c+1]!-vertices[a+1]!, vz=vertices[c+2]!-vertices[a+2]!;
    const nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx, len=Math.hypot(nx,ny,nz);
    facetNormals.push(nx/len,ny/len,nz/len,0);
  }
  return {positions: vertices, indices: Uint16Array.from(indices), facetNormals: Float32Array.from(facetNormals)};
}

// A ray from the centre intersects a unique triangle of this radial mesh. Project it onto
// the generating cube face to fetch that triangle's exact object-space normal.
export const meteorFacetWgsl = `
@group(2) @binding(1) var<storage,read> facets: array<vec4f>;
fn meteorFacet(dir: vec3f) -> vec3f {
  let a = abs(dir);
  var face = 0u; var uv = vec2f(0);
  if (a.x >= a.y && a.x >= a.z) {
    face = select(1u,0u,dir.x>=0.0); uv=vec2f(select(dir.z,-dir.z,dir.x>=0.0),dir.y)/max(a.x,1.e-6);
  } else if (a.y >= a.z) {
    face = select(3u,2u,dir.y>=0.0); uv=vec2f(dir.x,select(dir.z,-dir.z,dir.y>=0.0))/a.y;
  } else {
    face = select(5u,4u,dir.z>=0.0); uv=vec2f(select(-dir.x,dir.x,dir.z>=0.0),dir.y)/a.z;
  }
  let grid=clamp(uv*0.5+0.5,vec2f(0),vec2f(1))*${cells}.0;
  let cell=min(vec2u(grid),vec2u(${cells-1}u));
  let local=grid-vec2f(cell);
  let tri=2u*((face*${cells}u+cell.y)*${cells}u+cell.x)+select(0u,1u,local.y>local.x);
  return facets[tri].xyz;
}
fn meteorMaterial(delta:vec3f)->vec4f {
  let rotation=mat3x3f(frame.view[0].xyz,frame.view[1].xyz,frame.view[2].xyz);
  return vec4f(rotation*meteorFacet(transpose(rotation)*delta),0.1);
}`;
