import type { TerraTerrainDraw } from '@realityfork/terra/render';
import type { V3 } from '../common.ts';
import common from './scenery.wgsl?raw';

export type Vec3 = [number, number, number];

export function unit(v: V3): Vec3 {
  const length = Math.hypot(...v) || 1;
  return [v[0]/length, v[1]/length, v[2]/length];
}

export function cross(a: V3, b: V3): Vec3 {
  return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
}

export function basis(forward: V3) {
  const right = unit(cross(forward, [0, 1, 0]));
  return { right, up: unit(cross(right, forward)) };
}

export function seeded(seed: number) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

type ExtraBindings = {
  entries: GPUBindGroupEntry[];
  bytes: number;
  destroy(): void;
};

export async function createScenery(device: GPUDevice, label: string, code: string,
  prepare?: (device: GPUDevice, shader: GPUShaderModule) => Promise<ExtraBindings>) {
  const shader = device.createShaderModule({ label, code: common + code });
  const pipeline = await device.createRenderPipelineAsync({
    label, layout: 'auto',
    vertex: { module: shader, entryPoint: 'sceneryVertex' },
    fragment: { module: shader, entryPoint: 'sceneColor', targets: [{ format: 'rgba16float' }] },
    depthStencil: { format: 'depth24plus', depthCompare: 'always', depthWriteEnabled: false },
  });
  const uniform = device.createBuffer({ label, size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  let extra: ExtraBindings | undefined;
  let bind: GPUBindGroup;
  try {
    extra = await prepare?.(device, shader);
    bind = device.createBindGroup({
      layout:pipeline.getBindGroupLayout(0), entries:[{ binding:0, resource:{buffer:uniform} }, ...(extra?.entries ?? [])],
    });
  } catch (error) {
    extra?.destroy(); uniform.destroy(); throw error;
  }
  const data = new Float32Array(32);
  const draw: TerraTerrainDraw = {
    gpuBytes: uniform.size + (extra?.bytes ?? 0),
    setMesh() {},
    encode(pass) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      pass.draw(3);
      return 1;
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(() => {});
      extra?.destroy(); uniform.destroy();
    },
  };
  return {
    draw, data,
    submit(eye: V3, look: V3, canvas: HTMLCanvasElement, time: number, fov: number) {
      const forward = unit(look);
      const { right, up } = basis(forward);
      data.set(eye, 0);
      data[3] = time;
      data.set(forward, 4);
      data[7] = Math.tan(fov/2);
      data.set(right, 8);
      data[11] = canvas.width/canvas.height;
      data.set(up, 12);
      data[15] = canvas.height;
      device.queue.writeBuffer(uniform, 0, data);
    },
  };
}
