import type { TerraTerrainDraw } from '@realityfork/terra/render';
import type { V3 } from '../common.ts';
import { basis,unit } from './scenery.ts';
import scenery from './scenery.wgsl?raw';
import terrain from './canopy-atlas-terrain.wgsl?raw';
import shader from './canopy-atlas.wgsl?raw';

const cells = 192;
const levels = 6;
const baseStep = 2.5;
const alignment = baseStep*2**(levels-1);
const riverSegments = 4608;

function gridIndices(ring: boolean) {
  const innerStart = cells/4, innerEnd = cells-innerStart;
  const indices = new Uint16Array(cells*cells*6*(ring ? .75 : 1));
  let offset = 0;
  for (let z=0;z<cells;z++) for (let x=0;x<cells;x++) {
    if (ring && x>=innerStart && x<innerEnd && z>=innerStart && z<innerEnd) continue;
    const i = z*(cells+1)+x;
    const nextRow = i+cells+1;
    indices.set([i,nextRow,i+1,i+1,nextRow,nextRow+1],offset);
    offset += 6;
  }
  return indices;
}

export async function createCanopyDraw(device: GPUDevice) {
  const config = `\nconst gridCells = ${cells}u;\nconst gridStep = f32(${baseStep});\nconst riverSegments = ${riverSegments}.0;\n`;
  const module = device.createShaderModule({label:'Canopy Atlas terrain and orbit',code:scenery+config+terrain+shader});
  const format = 'rgba16float';
  const depth = {format:'depth24plus' as const,depthWriteEnabled:true,depthCompare:'less' as const};
  const [bake,sky,land,water] = await Promise.all([
    device.createComputePipelineAsync({
      label:'Canopy rebuild terrain heights',layout:'auto',compute:{module,entryPoint:'bakeTerrain'},
    }),
    device.createRenderPipelineAsync({
      label:'Canopy sky and orbit',layout:'auto',vertex:{module,entryPoint:'sceneryVertex'},
      fragment:{module,entryPoint:'sceneColor',targets:[{format}]},
      depthStencil:{...depth,depthWriteEnabled:false,depthCompare:'always'},
    }),
    device.createRenderPipelineAsync({
      label:'Canopy terrain grid',layout:'auto',vertex:{module,entryPoint:'terrainVertex'},
      fragment:{module,entryPoint:'terrainColor',targets:[{format}]},
      primitive:{cullMode:'back'},depthStencil:depth,
    }),
    device.createRenderPipelineAsync({
      label:'Canopy river',layout:'auto',vertex:{module,entryPoint:'riverVertex'},
      fragment:{module,entryPoint:'riverColor',targets:[{format}]},
      primitive:{topology:'triangle-strip',cullMode:'none'},depthStencil:depth,
    }),
  ]);
  const data = new Float32Array(32);
  const uniform = device.createBuffer({label:'Canopy camera',size:data.byteLength,
    usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
  const heights = device.createBuffer({label:'Canopy cached terrain vertices',
    size:(cells+1)**2*levels*4,usage:GPUBufferUsage.STORAGE});
  const coreIndices = gridIndices(false), outerIndices = gridIndices(true);
  const makeIndex = (label: string, values: Uint16Array<ArrayBuffer>) => {
    const index = device.createBuffer({label,size:values.byteLength,usage:GPUBufferUsage.INDEX|GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(index,0,values);
    return index;
  };
  const core = makeIndex('Canopy center grid',coreIndices);
  const outer = makeIndex('Canopy outer grid',outerIndices);
  const frame = {binding:0,resource:{buffer:uniform}};
  const bakeGroup = device.createBindGroup({layout:bake.getBindGroupLayout(0),
    entries:[frame,{binding:2,resource:{buffer:heights}}]});
  const landGroup = device.createBindGroup({layout:land.getBindGroupLayout(0),
    entries:[frame,{binding:1,resource:{buffer:heights}}]});
  const skyGroup = device.createBindGroup({layout:sky.getBindGroupLayout(0),entries:[frame]});
  const waterGroup = device.createBindGroup({layout:water.getBindGroupLayout(0),entries:[frame]});
  let anchorX = Infinity, anchorZ = Infinity, orbital = false;
  const draw: TerraTerrainDraw = {
    gpuBytes:uniform.size+heights.size+core.size+outer.size,
    setMesh() {},
    encode(pass) {
      pass.setPipeline(sky);
      pass.setBindGroup(0,skyGroup);
      pass.draw(3);
      if (orbital) return 1;
      pass.setPipeline(land);
      pass.setBindGroup(0,landGroup);
      pass.setIndexBuffer(core,'uint16');
      pass.drawIndexed(coreIndices.length);
      pass.setIndexBuffer(outer,'uint16');
      pass.drawIndexed(outerIndices.length,levels-1,0,0,1);
      pass.setPipeline(water);
      pass.setBindGroup(0,waterGroup);
      pass.draw((riverSegments+1)*2);
      return 1+(coreIndices.length+outerIndices.length*(levels-1))/3+riverSegments*2;
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(()=>{});
      for (const buffer of [uniform,heights,core,outer]) buffer.destroy();
    },
  };

  return {
    draw,data,
    submit(eye: V3, look: V3, canvas: HTMLCanvasElement, time: number, fov: number, isOrbital: boolean) {
      orbital = isOrbital;
      const forward = unit(look);
      const {right,up} = basis(forward);
      data.set([...eye,time],0);
      data.set([...forward,Math.tan(fov/2)],4);
      data.set([...right,canvas.width/canvas.height],8);
      data.set([...up,canvas.height],12);
      const x = Math.round(eye[0]/alignment)*alignment;
      const z = Math.round(eye[2]/alignment)*alignment;
      data.set([x,z],20);
      device.queue.writeBuffer(uniform,0,data);
      if (orbital || (anchorX===x && anchorZ===z)) return;
      anchorX = x; anchorZ = z;
      const encoder = device.createCommandEncoder({label:'Canopy cache update'});
      const pass = encoder.beginComputePass();
      pass.setPipeline(bake);
      pass.setBindGroup(0,bakeGroup);
      pass.dispatchWorkgroups(Math.ceil((cells+1)/8),Math.ceil((cells+1)/8),levels);
      pass.end();
      device.queue.submit([encoder.finish()]);
    },
  };
}
