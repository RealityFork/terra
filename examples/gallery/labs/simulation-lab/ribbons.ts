import { camera, frame, renderer, size, type V3 } from '../common.ts';
import type { View } from '../ui.ts';
import type { TerraTerrainDraw } from '@realityfork/terra/render';

const strands = 3;
const rings = 84;
const sides = 14;
const stride = 10;
const tau = 2 * Math.PI;
const palettes = [
  [[0.11, 0.73, 0.94], [0.99, 0.27, 0.08], [0.42, 0.31, 0.86]],
  [[0.42, 0.20, 1.00], [1.00, 0.17, 0.48], [0.39, 0.92, 0.86]],
  [[0.10, 0.75, 0.48], [0.96, 0.71, 0.21], [0.16, 0.47, 0.92]],
] as const;

const colorSource = /* wgsl */ `
struct Frame {
  clip: mat4x4<f32>,
  info: vec4<f32>,
}
@group(0) @binding(0) var<uniform> frame: Frame;
struct Vertex {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
  @location(3) strand: f32,
}
@vertex fn tubeVertex(@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>, @location(3) strand: f32) -> Vertex {
  return Vertex(frame.clip * vec4<f32>(position, 1), position, normal, color, strand);
}
@fragment fn tubeColor(in: Vertex) -> @location(0) vec4<f32> {
  let eye = normalize(vec3<f32>(0, 0, 11.8) - in.world);
  let n = normalize(in.normal);
  let top = normalize(vec3<f32>(-0.23, 0.80, 0.62));
  let glint = pow(max(0.0, dot(n, normalize(top + eye))), 65.0) * 2.9;
  let reflection = reflect(-eye, n);
  let strip = pow(max(0.0, dot(reflection, normalize(vec3<f32>(0.80, -0.29, 0.40)))), 27.0);
  let lobe = max(0.0, dot(n, top));
  let rim = pow(1.0 - max(0.0, dot(n, eye)), 3.4);
  let band = 0.78 + 0.22 * sin(22.0 * in.strand - frame.info.z * 3.7);
  let color = in.color * ((0.19 + 0.86 * lobe) * band + rim * 0.75) +
    vec3<f32>(0.82, 0.9, 1) * glint + in.color * strip * 1.28;
  return vec4<f32>(color, 1);
}
@vertex fn backVertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let quad = array<vec2<f32>, 3>(vec2<f32>(-1, -1), vec2<f32>(3, -1), vec2<f32>(-1, 3));
  return vec4<f32>(quad[i], 0.999, 1);
}
@fragment fn backColor(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = pixel.xy / frame.info.xy;
  let q = uv * 2.0 - 1.0;
  let pool = exp(-dot(q * vec2<f32>(1.08, 1.34), q * vec2<f32>(1.08, 1.34)) * 1.58);
  let grid = fract((pixel.xy - frame.info.xy * 0.5) / max(frame.info.y * 0.062, 10.0) + 0.5) - 0.5;
  let marks = 1.0 - smoothstep(0.02, 0.063, length(grid));
  let color = mix(vec3<f32>(0.008, 0.009, 0.019), vec3<f32>(0.049, 0.065, 0.112), pool);
  return vec4<f32>(color + vec3<f32>(0.020, 0.033, 0.049) * marks * pool, 1);
}
`;

function unit(x: number, y: number, z: number): V3 {
  const length = Math.hypot(x, y, z) || 1;
  return [x / length, y / length, z / length];
}

async function buildRibbons(device: GPUDevice) {
  const shader = device.createShaderModule({ label: 'Chromatic Ribbons', code: colorSource });
  const format: GPUTextureFormat = 'rgba16float';
  const [tube, back] = await Promise.all([
    device.createRenderPipelineAsync({
      label: 'Ribbon geometry', layout: 'auto',
      vertex: { module: shader, entryPoint: 'tubeVertex', buffers: [{ arrayStride: stride * 4, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x3' },
        { shaderLocation: 3, offset: 36, format: 'float32' },
      ] }] },
      fragment: { module: shader, entryPoint: 'tubeColor', targets: [{ format }] },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    }),
    device.createRenderPipelineAsync({
      label: 'Ribbon backdrop', layout: 'auto',
      vertex: { module: shader, entryPoint: 'backVertex' }, fragment: { module: shader, entryPoint: 'backColor', targets: [{ format }] },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' },
    }),
  ]);
  const indices = new Uint16Array(strands * (rings - 1) * sides * 6);
  let at = 0;
  for (let strand = 0; strand < strands; strand++) for (let ring = 0; ring < rings - 1; ring++) for (let side = 0; side < sides; side++) {
    const start = (strand * rings + ring) * sides;
    const a = start + side, b = start + (side + 1) % sides;
    indices.set([a, a + sides, b, b, a + sides, b + sides], at);
    at += 6;
  }
  const positions = new Float32Array(strands * rings * 3);
  const vertices = new Float32Array(strands * rings * sides * stride);
  const uniformData = new Float32Array(20);
  const uniform = device.createBuffer({ size: uniformData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const vertexBuffer = device.createBuffer({ size: vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const indexBuffer = device.createBuffer({ size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(indexBuffer, 0, indices);
  const bind = (pipeline: GPURenderPipeline) => device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniform } }],
  });
  const tubeBinding = bind(tube), backBinding = bind(back);
  let initial = true;
  const angles = Array.from({ length: sides }, (_, side) => [Math.cos(side * tau / sides), Math.sin(side * tau / sides)] as const);

  const draw: TerraTerrainDraw = {
    gpuBytes: uniform.size + vertexBuffer.size + indexBuffer.size,
    setMesh() {},
    encode(pass) {
      pass.setPipeline(back); pass.setBindGroup(0, backBinding); pass.draw(3);
      pass.setPipeline(tube); pass.setBindGroup(0, tubeBinding);
      pass.setVertexBuffer(0, vertexBuffer); pass.setIndexBuffer(indexBuffer, 'uint16');
      pass.drawIndexed(indices.length);
      return 1 + indices.length / 3;
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(() => {});
      uniform.destroy(); vertexBuffer.destroy(); indexBuffer.destroy();
    },
  };
  return {
    draw,
    update(clip: Float32Array, width: number, height: number, time: number, dt: number, cursor: readonly [number, number],
      following: number, palette: typeof palettes[number], burst: number) {
      for (let strand = 0; strand < strands; strand++) {
        const phase = strand * tau / strands;
        for (let ring = 0; ring < rings; ring++) {
          const fraction = ring / (rings - 1);
          const theta = fraction * tau * .88 + time * .48 + phase * .18;
          const phaseTail = theta + phase;
          const idleX = Math.cos(theta) * (2.78 + strand * .36) + Math.sin(phaseTail * 2.1) * .41;
          const idleY = Math.sin(theta * 2.03 + phase * .54) * 1.15 + .58 * Math.sin(phaseTail);
          const idleZ = Math.sin(phaseTail * 1.13) * 1.09 + strand * .21;
          const pull = following * (1 - fraction) ** 2.4;
          const activeX = cursor[0] + Math.cos(time * 1.45 + phase) * .29 * (1 - fraction);
          const activeY = cursor[1] + Math.sin(time * 1.45 + phase) * .29 * (1 - fraction);
          const expansion = 1 + burst * .32 * Math.sin(fraction * Math.PI);
          const desired: V3 = [
            (idleX + (activeX - idleX) * pull) * expansion,
            (idleY + (activeY - idleY) * pull) * expansion,
            idleZ + Math.sin(phaseTail * 2 - time) * burst * .54,
          ];
          const at = (strand * rings + ring) * 3;
          const blend = initial ? 1 : 1 - Math.exp(-dt * (15.0 - fraction * 8.0));
          for (let i = 0; i < 3; i++) positions[at+i] = positions[at+i]! + (desired[i]! - positions[at+i]!) * blend;
        }
        let across: V3 = [0, 0, 1];
        for (let ring = 0; ring < rings; ring++) {
          const at = (strand * rings + ring) * 3;
          const from = Math.max(ring - 1, 0) * 3 + strand * rings * 3;
          const to = Math.min(ring + 1, rings - 1) * 3 + strand * rings * 3;
          const tangent = unit(positions[to]! - positions[from]!, positions[to+1]! - positions[from+1]!, positions[to+2]! - positions[from+2]!);
          if (ring === 0 && Math.abs(tangent[2]) > .9) across = [0, 1, 0];
          const aligned = tangent[0]*across[0]+tangent[1]*across[1]+tangent[2]*across[2];
          across = unit(across[0]-aligned*tangent[0], across[1]-aligned*tangent[1], across[2]-aligned*tangent[2]);
          const up: V3 = [tangent[1]*across[2]-tangent[2]*across[1], tangent[2]*across[0]-tangent[0]*across[2], tangent[0]*across[1]-tangent[1]*across[0]];
          const progress = ring / (rings - 1);
          const radius = Math.max(.002, (.13 + .055 * Math.sin(progress * Math.PI + .7)) * Math.max(0.0, Math.sin(progress * Math.PI)) ** .31
            * (1.1 + .11 * Math.sin(progress * 14 - time * 2 + phase)));
          const tint = palette[strand]!;
          for (let side = 0; side < sides; side++) {
            const [c, s] = angles[side]!;
            const nx = across[0]*c + up[0]*s, ny = across[1]*c + up[1]*s, nz = across[2]*c + up[2]*s;
            vertices.set([positions[at]!+nx*radius, positions[at+1]!+ny*radius, positions[at+2]!+nz*radius,
              nx,ny,nz,...tint, progress], ((strand*rings+ring)*sides+side)*stride);
          }
        }
      }
      initial = false;
      uniformData.set(clip,0); uniformData.set([width,height,time,0],16);
      device.queue.writeBuffer(uniform,0,uniformData);
      device.queue.writeBuffer(vertexBuffer,0,vertices);
    },
  };
}

export async function mountRibbons(view: View) {
  const { canvas } = view;
  const render = await renderer(canvas,{ hdrBloom:{ threshold:0.55, knee:.25, intensity:.48, radius:4 } });
  const controller = new AbortController();
  let ribbons: Awaited<ReturnType<typeof buildRibbons>> | undefined;
  const dispose = async () => {
    controller.abort();
    await ribbons?.draw.dispose();
    await render.dispose();
  };
  try {
    const geometry = ribbons = await buildRibbons(render.device);
    const palette = view.choice('Palette',['Copper tide','Ultraviolet','Spring glass']);
    const speed = view.range('Flow speed',0,2,1,0.05);
    let tracking = false, follow = 0, time = 0, burst = 0, paused = false;
    const cursor: [number, number] = [0, 0];
    view.button('Pulse', () => { burst = 1; });
    view.button('Pause', button => {
      paused = !paused;
      button.textContent = paused ? 'Resume' : 'Pause';
      button.setAttribute('aria-pressed', String(paused));
    }).setAttribute('aria-pressed','false');
    const signal = controller.signal;
    canvas.addEventListener('pointermove', event => {
      const rect = canvas.getBoundingClientRect();
      const extent = Math.min(7.3, 3.8 * rect.width / rect.height);
      cursor[0] = (2 * (event.clientX - rect.left) / rect.width - 1) * extent;
      cursor[1] = (1 - 2 * (event.clientY - rect.top) / rect.height) * 3.35;
      tracking = true;
    }, { signal });
    canvas.addEventListener('pointerleave', () => { tracking = false; }, { signal });
    canvas.addEventListener('pointerdown', () => { burst = 1; }, { signal });
    canvas.addEventListener('keydown', event => {
      const direction = { ArrowLeft: [-1,0], ArrowRight: [1,0], ArrowUp: [0,1], ArrowDown: [0,-1] }[event.key];
      if (!direction) return;
      event.preventDefault(); tracking = true;
      cursor[0] = Math.max(-4.5,Math.min(4.5,cursor[0]+direction[0]!*.35));
      cursor[1] = Math.max(-2.7,Math.min(2.7,cursor[1]+direction[1]!*.32));
    }, { signal });
    canvas.addEventListener('blur', () => { tracking = false; }, { signal });
    view.hint('Move the pointer or use the arrow keys to draw the ribbons toward you. Click to send a pulse.', {
      text: 'Inspiration idea · Kevin Levron, Tubes Cursor', href: 'https://codepen.io/soju22/pen/qEbdVjK',
    });
    view.run(async (_clock, dt) => {
      const resize = size(canvas,render,1.16);
      if (resize) await resize;
      const aspect = canvas.width / canvas.height;
      const pose = camera([0,0,11.8 * Math.max(1,.91/aspect)],[0,0,0],aspect,.72);
      if (!paused) {
        time += dt * speed.valueAsNumber;
        burst *= Math.exp(-dt * 3.7);
        follow += (Number(tracking) - follow) * (1 - Math.exp(-dt * 6));
      }
      geometry.update(pose.clip,canvas.width,canvas.height,time,paused?0:dt,cursor,follow,palettes[palette.selectedIndex]!,burst);
      render.render(frame(pose,[0.008,0.009,0.019]), { terrain:geometry.draw });
    }, () => { void dispose(); });
  } catch (error) {
    await dispose();
    throw error;
  }
}
