import type { TerraTerrainDraw } from '@realityfork/terra/render';
import type { camera } from '../common.ts';
import { capacity, columns, rows } from './compute.ts';
import source from './chamber.wgsl?raw';

// One indexed lid and four skirts. Each edge shares exactly the same heights
// as the sim, even when the tank is squeezed while paused.
function gridIndices() {
  const values: number[] = [];
  function quad(a: number, b: number, c: number, d: number) {
    values.push(a,c,b,b,c,d);
  }
  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < columns - 1; i++) {
      const k = j * columns + i;
      quad(k, k + 1, k + columns, k + columns + 1);
    }
  }
  let edge = columns * rows;
  for (const n of [columns, columns, rows, rows]) {
    for (let i = 0; i < n - 1; i++) {
      const k = edge + i * 2;
      quad(k, k + 2, k + 1, k + 3);
    }
    edge += n * 2;
  }
  return new Uint16Array(values);
}

export async function createChamber(device: GPUDevice, buffers: readonly GPUBuffer[], tracers: GPUBuffer) {
  const module = device.createShaderModule({ label: 'Refraction tank', code: source });
  const pipeline = (vertex: string, fragment: string) => device.createRenderPipelineAsync({
    label: vertex, layout: 'auto',
    vertex: { module, entryPoint: vertex },
    fragment: { module, entryPoint: fragment, targets: [{ format: 'rgba16float' }] },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const [floor, water, markers] = await Promise.all([
    pipeline('floorVertex','floorColor'), pipeline('waterVertex','waterColor'), pipeline('markerVertex','markerColor'),
  ]);
  const data = new Float32Array(32);
  const uniform = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const indices = gridIndices();
  const mesh = device.createBuffer({ size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(mesh, 0, indices);
  const bind = (pipe: GPURenderPipeline, ...storage: GPUBuffer[]) => device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: [uniform, ...storage].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const floorGroup = bind(floor);
  const waterGroups = buffers.map(b => bind(water,b));
  const tracerGroups = buffers.map(b => bind(markers,b,tracers));
  let index = 0, count = 0, showWater = true;
  const draw: TerraTerrainDraw = {
    get gpuBytes() { return uniform.size + mesh.size; },
    setMesh() {},
    encode(pass) {
      pass.setPipeline(floor); pass.setBindGroup(0, floorGroup); pass.draw(6);
      if (showWater) {
        pass.setPipeline(water); pass.setBindGroup(0, waterGroups[index]!);
        pass.setIndexBuffer(mesh, 'uint16');
        pass.drawIndexed(indices.length);
        pass.setPipeline(markers); pass.setBindGroup(0, tracerGroups[index]!); pass.draw(6,capacity);
        return 2 + indices.length / 3 + 2 * capacity;
      }
      pass.setPipeline(markers); pass.setBindGroup(0, tracerGroups[index]!); pass.draw(6,count);
      return 2 + count * 2;
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(() => {});
      uniform.destroy(); mesh.destroy();
    },
  };
  return {
    draw,
    update(pose: ReturnType<typeof camera>, halfWidth: number, time: number, active: number, population: number, liquid: boolean) {
      index = active; count = population; showWater = liquid;
      data.set(pose.clip);
      data.set([...pose.eye, time, columns, rows, halfWidth, 2.36], 16);
      const m = pose.view;
      data.set([m[0]!,m[4]!,m[8]!,Number(liquid),m[1]!,m[5]!,m[9]!,0], 24);
      device.queue.writeBuffer(uniform, 0, data);
    },
  };
}
