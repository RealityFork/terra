import type { TerraTerrainDraw, terraOrbitPerspectiveFrame } from '@realityfork/terra/render';

type View = ReturnType<typeof terraOrbitPerspectiveFrame>;

// Roll both the projected geometry and the basis used to reconstruct rays.
export function bank(view: View, radians: number) {
  const c = Math.cos(radians), s = Math.sin(radians);
  for (const matrix of [view.view, view.clip]) {
    const aspect = matrix === view.clip ? view.projection[5]! / view.projection[0]! : 1;
    for (let i = 0; i < 16; i += 4) {
      const x = matrix[i]!, y = matrix[i + 1]!;
      matrix[i] = c * x - s * y / aspect;
      matrix[i + 1] = s * x * aspect + c * y;
    }
  }
}

const header = /* wgsl */ `
struct Sky {
  eye: vec3f, time: f32,
  right: vec3f, value: f32,
  up: vec3f, pad: f32,
  forward: vec4f,
}
@group(0) @binding(0) var<uniform> sky: Sky;
struct Ray {
  @builtin(position) clip: vec4f,
  @location(0) dir: vec3f,
  @location(1) uv: vec2f,
}
@vertex fn horizon(@builtin(vertex_index) id: u32) -> Ray {
  let p = vec2f(f32((id << 1u) & 2u), f32(id & 2u)) * 2. - 1.;
  let dir = sky.forward.xyz + p.x * sky.right + p.y * sky.up;
  return Ray(vec4f(p,1,1), dir, p);
}
fn hash(p: vec2f) -> f32 {
  var q = fract(p.xyx * vec3f(.1031,.103,.0973));
  q += dot(q,q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
fn noise(p: vec2f) -> f32 {
  let i = floor(p);
  let u = smoothstep(vec2f(0), vec2f(1), fract(p));
  return mix(mix(hash(i),hash(i+vec2f(1,0)),u.x),
             mix(hash(i+vec2f(0,1)),hash(i+1.),u.x),u.y);
}
fn clouds(p: vec2f) -> f32 {
  let m = mat2x2f(1.63,1.22,-1.22,1.63);
  let q = m*p + 19.;
  let r = m*q + 5.;
  return .49*noise(p) + .27*noise(q) + .15*noise(r) + .09*noise(m*r);
}
`;

// Both exhibits render into the same linear HDR pass as their rigid meshes.
// Depth 1 fills the background without occluding any of the scene.
export async function atmosphere(device: GPUDevice, fragment: string) {
  const module = device.createShaderModule({ label: 'Gallery atmosphere', code: header + fragment });
  const pipeline = await device.createRenderPipelineAsync({
    label: 'Gallery atmosphere', layout: 'auto',
    vertex: { module, entryPoint: 'horizon' },
    fragment: { module, entryPoint: 'radiance', targets: [{ format: 'rgba16float' }] },
    depthStencil: { format: 'depth24plus', depthCompare: 'less-equal', depthWriteEnabled: false },
  });
  const values = new Float32Array(16);
  const buffer = device.createBuffer({ size: values.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer } }],
  });
  const draw: TerraTerrainDraw = {
    gpuBytes: buffer.size,
    setMesh() {},
    encode(pass) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.draw(3);
      return 1;
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(() => {});
      buffer.destroy();
    },
  };
  return {
    draw,
    update(view: View, seconds: number, value: number) {
      values.set(view.eye);
      values[3] = seconds;
      values[7] = value;
      for (let i = 0; i < 3; i++) {
        values[4+i] = view.view[i*4]! / view.projection[0]!;
        values[8+i] = view.view[i*4+1]! / view.projection[5]!;
        values[12+i] = -view.view[i*4+2]!;
      }
      device.queue.writeBuffer(buffer, 0, values);
    },
  };
}
