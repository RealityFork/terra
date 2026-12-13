import { createTerraBox, type TerraTerrainDraw } from '@realityfork/terra/render';
import type { V3 } from '../common.ts';
import { basis, unit } from './scenery.ts';
import { lightGrid,moonHeightRange,type GardenLighting } from './winter-maze-lights.ts';
import { createWinterFoliage } from './winter-maze-foliage.ts';
import { snowTerrainIndices,snowTerrainVertices } from './winter-maze-snow.ts';
import { createGardenTracks } from './winter-maze-tracks.ts';
import common from './scenery.wgsl?raw';
import material from './winter-maze.wgsl?raw';
import detail from './winter-maze-details.wgsl?raw';

export async function createGardenDraw(device: GPUDevice, initial: GardenLighting, walls: Uint32Array) {
  const shader = device.createShaderModule({
    label:'Frostgarden surface, lamps and snow',
    code:common+`\nconst moonHeightRange = ${moonHeightRange};\n`+material+detail,
  });
  const bindingLayout = device.createBindGroupLayout({
    entries:[
      { binding:0, visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT, buffer:{ type:'uniform' } },
      { binding:1, visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT, buffer:{ type:'read-only-storage' } },
      { binding:2, visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT, buffer:{ type:'read-only-storage' } },
      { binding:3, visibility:GPUShaderStage.FRAGMENT, texture:{ sampleType:'float' } },
      { binding:4, visibility:GPUShaderStage.FRAGMENT, sampler:{ type:'filtering' } },
      { binding:5, visibility:GPUShaderStage.FRAGMENT, buffer:{ type:'read-only-storage' } },
      { binding:6, visibility:GPUShaderStage.FRAGMENT, texture:{ sampleType:'float' } },
    ],
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts:[bindingLayout] });
  const color = { format:'rgba16float' as const };
  const depth = { format:'depth24plus' as const, depthWriteEnabled:true, depthCompare:'less' as const };
  const vertexAttributes = [{ arrayStride:24, attributes:[
    { shaderLocation:0, offset:0, format:'float32x3' as const },
    { shaderLocation:1, offset:12, format:'float32x3' as const },
  ] }];
  const [scene, drifts, lanterns, snow] = await Promise.all([
    device.createRenderPipelineAsync({
      label:'Frostgarden DDA surface', layout,
      vertex:{ module:shader, entryPoint:'sceneryVertex' },
      fragment:{ module:shader, entryPoint:'sceneColor', targets:[color] },
      depthStencil:{ ...depth, depthCompare:'always' },
    }),
    device.createRenderPipelineAsync({
      label:'Frostgarden snowdrifts', layout,
      vertex:{ module:shader, entryPoint:'driftVertex', buffers:vertexAttributes },
      fragment:{ module:shader, entryPoint:'driftColor', targets:[color] },
      primitive:{ cullMode:'back' },depthStencil:depth,
    }),
    device.createRenderPipelineAsync({
      label:'Frostgarden instanced lanterns', layout,
      vertex:{ module:shader, entryPoint:'lanternVertex', buffers:vertexAttributes },
      fragment:{ module:shader, entryPoint:'lanternColor', targets:[color] },
      primitive:{ cullMode:'back' },depthStencil:depth,
    }),
    device.createRenderPipelineAsync({
      label:'Frostgarden instanced snow crystals', layout,
      vertex:{ module:shader, entryPoint:'snowVertex' },
      fragment:{ module:shader, entryPoint:'snowColor', targets:[{
        ...color, blend:{
          color:{ srcFactor:'one', dstFactor:'one-minus-src-alpha' },
          alpha:{ srcFactor:'one', dstFactor:'one-minus-src-alpha' },
        },
      }] },
      depthStencil:{ ...depth, depthWriteEnabled:false },
    }),
  ]);

  const data = new Float32Array(32);
  const makeBuffer = (label: string, size: number, usage: number) =>
    device.createBuffer({ label, size, usage:usage|GPUBufferUsage.COPY_DST });
  const uniform = makeBuffer('Frostgarden camera',data.byteLength,GPUBufferUsage.UNIFORM);
  const grid = makeBuffer('Frostgarden wall and light masks',initial.grid.byteLength,GPUBufferUsage.STORAGE);
  const fixtures = makeBuffer('Frostgarden lantern data',initial.fixtures.byteLength,GPUBufferUsage.STORAGE);
  const cube = createTerraBox();
  const packed = new Float32Array(cube.positions.length*2);
  for (let i=0;i<cube.positions.length;i+=3) {
    packed.set(cube.positions.subarray(i,i+3),i*2);
    packed.set(cube.normals!.subarray(i,i+3),i*2+3);
  }
  const indices = new Uint16Array(cube.indices);
  const vertex = makeBuffer('Frostgarden lantern vertices',packed.byteLength,GPUBufferUsage.VERTEX);
  const index = makeBuffer('Frostgarden lantern indices',indices.byteLength,GPUBufferUsage.INDEX);
  device.queue.writeBuffer(vertex,0,packed);
  device.queue.writeBuffer(index,0,indices);
  const driftVertices = snowTerrainVertices(walls);
  const initialDrifts = snowTerrainIndices(walls);
  let driftIndexCount = initialDrifts.count;
  const driftVertex = makeBuffer('Frostgarden snowdrift vertices',driftVertices.byteLength,GPUBufferUsage.VERTEX);
  const driftIndex = makeBuffer('Frostgarden snowdrift indices',initialDrifts.indices.byteLength,GPUBufferUsage.INDEX);
  device.queue.writeBuffer(driftIndex,0,initialDrifts.indices.subarray(0,driftIndexCount));
  device.queue.writeBuffer(driftVertex,0,driftVertices);
  const foliage = createWinterFoliage(device);
  const moonHorizon = device.createTexture({
    label:'Frostgarden moon shadow heights',size:[lightGrid,lightGrid],format:'rgba8unorm',
    usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST,
  });
  const tracks = createGardenTracks(device);
  const sampler = device.createSampler({
    minFilter:'linear',magFilter:'linear',mipmapFilter:'linear',addressModeU:'repeat',addressModeV:'repeat',
  });
  const bind = device.createBindGroup({
    layout:bindingLayout,
    entries:[
      ...[uniform,grid,fixtures].map((buffer,binding)=>({ binding, resource:{ buffer } })),
      { binding:3, resource:foliage.texture.createView() }, { binding:4, resource:sampler },
      { binding:5, resource:{ buffer:tracks.buffer } },
      { binding:6, resource:moonHorizon.createView() },
    ],
  });
  let lanternCount = 0;
  let snowCount = 0;
  function setLights(next: GardenLighting) {
    lanternCount = next.count;
    device.queue.writeBuffer(grid,0,next.grid);
    device.queue.writeBuffer(fixtures,0,next.fixtures);
    device.queue.writeTexture({ texture:moonHorizon },next.moonHorizon,
      { bytesPerRow:lightGrid*4 },[lightGrid,lightGrid]);
  }
  setLights(initial);
  const partCount = 9;
  const draw: TerraTerrainDraw = {
    gpuBytes: uniform.size+grid.size+fixtures.size+vertex.size+index.size+
      driftVertex.size+driftIndex.size+foliage.byteLength+tracks.buffer.size+initial.moonHorizon.byteLength,
    setMesh() {},
    encode(pass) {
      pass.setPipeline(scene);
      pass.setBindGroup(0,bind);
      pass.draw(3);
      pass.setPipeline(drifts);
      pass.setVertexBuffer(0,driftVertex);
      pass.setIndexBuffer(driftIndex,'uint16');
      pass.drawIndexed(driftIndexCount);
      pass.setPipeline(lanterns);
      pass.setVertexBuffer(0,vertex);
      pass.setIndexBuffer(index,'uint16');
      pass.drawIndexed(indices.length,lanternCount*partCount);
      if (snowCount) {
        pass.setPipeline(snow);
        pass.draw(6,snowCount);
      }
      return 1+(driftIndexCount+lanternCount*partCount*indices.length)/3+2*snowCount;
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(()=>{});
      for (const buffer of [uniform,grid,fixtures,vertex,index,driftVertex,driftIndex,tracks.buffer]) buffer.destroy();
      foliage.texture.destroy();
      moonHorizon.destroy();
    },
  };
  return {
    draw,data,tracks,
    setLayout(next: GardenLighting, nextWalls: Uint32Array) {
      const positions = snowTerrainVertices(nextWalls);
      const drifts = snowTerrainIndices(nextWalls);
      setLights(next);
      tracks.clear();
      driftIndexCount = drifts.count;
      device.queue.writeBuffer(driftVertex,0,positions);
      device.queue.writeBuffer(driftIndex,0,drifts.indices.subarray(0,driftIndexCount));
    },
    submit(eye: V3, look: V3, width: number, height: number, time: number, fov: number, density: number) {
      const lookDirection = unit(look);
      const { right,up } = basis(lookDirection);
      data.set(eye,0);
      data[3] = time;
      data.set(lookDirection,4);
      data[7] = Math.tan(fov/2);
      data.set(right,8);
      data[11] = width/height;
      data.set(up,12);
      data[15] = height;
      snowCount = Math.round(density*8200);
      device.queue.writeBuffer(uniform,0,data);
    },
  };
}
