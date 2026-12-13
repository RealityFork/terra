import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraParticleEmitterSimulation } from '../src/terra/particles/particle-gpu.ts';
import {
  createTerraGltfParticleEmitterScene,
  TERRA_PARTICLE_EMITTER_GLTF_EXTENSION,
  type TerraGltfParticleEmitterScene,
} from '../src/terra/gltf/gltf-particle-emitter-scene.ts';

const pointA = {
  seed: 11, shape: 'point', origin: [1,0,0], radius: 0, direction: [0,1,0],
  speed: { min: 2, max: 2 }, lifetime: { min: 4, max: 4 },
};
const pointB = {
  seed: 22, shape: 'point', origin: [0,2,0], radius: 0, direction: [1,0,0],
  speed: { min: 3, max: 3 }, lifetime: { min: 5, max: 5 },
};
function emitter(config: unknown, capacity=3, batchCapacity=2): Record<string, unknown> {
  return { capacity, batchCapacity, config };
}
function documentFixture(options: { required?: boolean; outsideScene?: boolean } = {}): Record<string, unknown> {
  const nodes: Record<string, unknown>[] = [
    { name:'parent-a', translation:[10,0,0], children:[1] },
    { name:'emitter-a', translation:[1,0,0], extensions:{ [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: emitter(pointA) } },
    { name:'emitter-b', translation:[-4,0,0], extensions:{ [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: emitter(pointB,2,1) } },
    { name:'outside', translation:[100,0,0], extensions:{ [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: emitter(pointA,1,1) } },
  ];
  const base: Record<string, unknown> = {
    asset:{version:'2.0'},
    extensionsUsed:[TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
    nodes,
    scenes:[{nodes:[0,2]}, {nodes:[3]}],
    scene:0,
  };
  if (options.required) base.extensionsRequired=[TERRA_PARTICLE_EMITTER_GLTF_EXTENSION];
  if (options.outsideScene) {
    (nodes[3]!.extensions as Record<string, unknown>)[TERRA_PARTICLE_EMITTER_GLTF_EXTENSION] = { broken:true };
  }
  return base;
}
function makeGlb(document: Record<string, unknown>): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonBytes = Math.ceil(json.byteLength / 4) * 4;
  const total = 20 + jsonBytes;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0,0x46546c67,true); view.setUint32(4,2,true); view.setUint32(8,total,true);
  view.setUint32(12,jsonBytes,true); view.setUint32(16,0x4e4f534a,true);
  bytes.fill(0x20,20,total); bytes.set(json,20);
  return bytes;
}
function translation(x:number,y:number,z:number): Float32Array {
  return new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);
}

interface MockBufferState { readonly size:number; destroyCount:number; readonly label:string; }
interface MockDevice {
  readonly device: GPUDevice;
  readonly buffers: MockBufferState[];
  readonly submissions: string[][];
  readonly parameterWrites: Array<{ readonly label: string; readonly bytes: Uint8Array }>;
  readonly submissionAttempts: number;
  readonly scopes: string[];
  lose():void;
  failPipelineAt?:number;
}
function createMockDevice(options:{failPipelineAt?:number;failSubmitAt?:number;failComputePassAt?:number}={}):MockDevice {
  const buffers:MockBufferState[]=[];
  const submissions:string[][]=[];
  const parameterWrites:Array<{readonly label:string;readonly bytes:Uint8Array}>=[];
  const scopes:string[]=[];
  let submissionAttempts=0;
  let computePassCount=0;
  let resolveLoss!:(info:GPUDeviceLostInfo)=>void;
  const lost=new Promise<GPUDeviceLostInfo>(resolve=>{resolveLoss=resolve;});
  let pipelineCount=0;
  const device:Record<string,unknown>={
    limits:{maxBufferSize:1<<20,maxStorageBufferBindingSize:1<<20,maxComputeWorkgroupsPerDimension:65_535},
    lost,
    pushErrorScope(filter:string){scopes.push(filter);},
    popErrorScope(){if(!scopes.pop())throw new Error('scope stack underflow');return Promise.resolve(null);},
    createBuffer(descriptor:{label?:string;size:number;usage:number;mappedAtCreation?:boolean}){
      const state={label:descriptor.label??'',size:descriptor.size,destroyCount:0};
      buffers.push(state);
      const bytes=new Uint8Array(new ArrayBuffer(descriptor.size));
      return {
        label:state.label,size:descriptor.size,usage:descriptor.usage,mapState:'unmapped',
        destroy(){state.destroyCount++;},
        getMappedRange(){return bytes.buffer;},
        unmap(){},
      };
    },
    createShaderModule(){return {getCompilationInfo:async()=>({messages:[]})};},
    createComputePipeline(){
      pipelineCount++;
      if(pipelineCount===options.failPipelineAt)throw new Error('injected pipeline failure');
      return {getBindGroupLayout(){return {};}}
    },
    createBindGroup(){return {};},
    queue:{
      writeBuffer(buffer:{label?:string},_offset:number,data:ArrayBuffer|ArrayBufferView){
        const source=data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer,data.byteOffset,data.byteLength);
        parameterWrites.push({label:buffer.label??'',bytes:Uint8Array.from(source)});
      },
      submit(commandBuffers:Array<{commands:Array<{label:string}>}>){
        submissionAttempts++;
        if(submissionAttempts===options.failSubmitAt)throw new Error('injected queue.submit failure');
        for(const commandBuffer of commandBuffers) submissions.push(commandBuffer.commands.map(command=>command.label));
      },
    },
    createCommandEncoder(descriptor:{label?:string}){
      const commands:Array<{label:string}>=[];
      return {
        beginComputePass(passDescriptor:{label?:string}){
          computePassCount++;
          if(computePassCount===options.failComputePassAt)throw new Error('injected compute pass encoding failure');
          let label=passDescriptor.label??'';
          return {
            setPipeline(){},setBindGroup(){},dispatchWorkgroups(){},
            end(){commands.push({label});},
          };
        },
        finish(){return {label:descriptor.label,commands};},
      };
    },
  };
  return {
    device:device as unknown as GPUDevice,
    buffers,
    submissions,
    parameterWrites,
    get submissionAttempts(){return submissionAttempts;},
    scopes,
    lose(){resolveLoss({reason:'unknown',message:'mock device lost'} as GPUDeviceLostInfo);},
    ...(options.failPipelineAt===undefined?{}:{failPipelineAt:options.failPipelineAt}),
  };
}
async function sceneFor(mock:MockDevice, document=documentFixture(), options={}) :Promise<TerraGltfParticleEmitterScene> {
  return createTerraGltfParticleEmitterScene(mock.device,makeGlb(document),options);
}

test('selected GLB scene owns independent node emitters and returns changing copied world transforms',async()=>{
  const mock=createMockDevice();
  const scene=await sceneFor(mock,documentFixture({required:true,outsideScene:true}));
  try{
    assert.equal(scene.status,'ready');
    assert.deepEqual(scene.bindings.map(binding=>binding.nodeIndex),[1,2]);
    assert.deepEqual(scene.bindings.map(binding=>binding.capacity),[3,2]);
    assert.equal(mock.buffers.length,8); // each simulation: state, step params, sampler output, sampler params
    const initial=scene.updateFrame();
    assert.equal(initial.mode,'particle-emitters');
    assert.deepEqual(initial.emitters.map(item=>item.nodeIndex),[1,2]);
    assert.equal(initial.emitters[0]!.worldMatrix[12],11);
    assert.equal(initial.emitters[1]!.worldMatrix[12],-4);

    const submits=scene.step(0,new Map([[1,2],[2,1]]));
    assert.equal(submits,2);
    assert.equal(mock.submissions.length,1,'all emitter dispatches share one queue submission');
    assert.deepEqual(mock.submissions[0],[
      'generate seeded emitter samples','update particles from GPU emitter samples',
      'generate seeded emitter samples','update particles from GPU emitter samples',
    ]);

    const before=mock.submissions.length;
    scene.importedScene!.getNode(0)!.setLocalMatrix(translation(20,0,0));
    const moved=scene.updateFrame();
    assert.equal(moved.mode,'particle-emitters');
    assert.equal(moved.emitters[0]!.worldMatrix[12],21);
    assert.equal(moved.emitters[1]!.worldMatrix[12],-4);
    assert.equal(mock.submissions.length,before,'transform snapshots do not dispatch or allocate');
    assert.equal(initial.emitters[0]!.worldMatrix[12],11,'prior frame matrix is an immutable snapshot');

    const missing=scene.updateFrame({worldMatrices:new Map()});
    assert.equal(missing.mode,'fallback');
    assert.match(missing.reason??'',/missing 4x4 world matrix/);
    assert.equal(scene.updateFrame().mode,'particle-emitters');
  }finally{
    scene.dispose(); scene.dispose();
  }
  assert.ok(mock.buffers.every(buffer=>buffer.destroyCount===1));
  assert.equal(mock.scopes.length,0);
  assert.throws(()=>scene.step(0,new Map()),/disposed/);
});

test('step validates every emitter batch before submitting any source',async()=>{
  const mock=createMockDevice();
  const scene=await sceneFor(mock);
  try{
    assert.throws(()=>scene.step(0,new Map([[1,1],[2,2]])),/batchCapacity/);
    assert.equal(mock.submissions.length,0);
    assert.throws(()=>scene.step(Number.NaN,new Map([[1,1]])),/dt/);
    assert.equal(mock.submissions.length,0);
    assert.throws(()=>scene.step(0,new Map([[99,1]])),/no particle emitter/);
    assert.equal(mock.submissions.length,0);
    assert.equal(scene.step(0,new Map([[1,1],[2,0]])),2);
    assert.equal(mock.submissions.length,1);
  }finally{scene.dispose();}
});

test('multi-emitter encoding and submit failures cancel every reservation and keep emission ids stable',async()=>{
  for(const failure of [
    {failSubmitAt:1},
    {failComputePassAt:4},
  ]){
    const mock=createMockDevice(failure);
    const scene=await sceneFor(mock);
    try{
      assert.throws(()=>scene.step(0,new Map([[1,1],[2,1]])),/injected (queue.submit|compute pass encoding) failure/);
      assert.equal(mock.submissions.length,0,'failed frame must not submit any emitter work');

      assert.equal(scene.step(0,new Map([[1,1],[2,1]])),2);
      assert.equal(scene.step(0,new Map([[1,1],[2,1]])),2);
      assert.equal(mock.submissions.length,2,'each successful frame has one shared submission');

      const emissionIds=mock.parameterWrites
        .filter(write=>write.label==='CPU/GPU emitter fixture params')
        .map(write=>new DataView(write.bytes.buffer,write.bytes.byteOffset,write.bytes.byteLength).getUint32(12,true));
      assert.deepEqual(emissionIds,[0,0,0,0,0,0,1,1],
        'failed frame must not advance either emitter sequence');
    }finally{scene.dispose();}
    assert.ok(mock.buffers.every(buffer=>buffer.destroyCount===1));
    assert.equal(mock.scopes.length,0);
  }
});

test('encoded particle step token blocks reentry/dispose until explicit cancel and preserves ring state',async()=>{
  const mock=createMockDevice();
  const simulation=await createTerraParticleEmitterSimulation(mock.device,3,pointA.seed,pointA,1);
  const encoder=mock.device.createCommandEncoder();
  const token=simulation.encodeStepWithEmitter(encoder,0,1);
  assert.throws(()=>simulation.encodeStepWithEmitter(mock.device.createCommandEncoder(),0,1),/already has an encoded step pending/);
  assert.throws(()=>simulation.dispose(),/cancel or commit the encoded particle step/);
  token.cancel();
  assert.doesNotThrow(()=>token.cancel());
  assert.throws(()=>token.commit(),/already settled/);
  simulation.stepWithEmitter(0,1);
  assert.equal(mock.submissions.length,1);
  const emissionIds=mock.parameterWrites
    .filter(write=>write.label==='CPU/GPU emitter fixture params')
    .map(write=>new DataView(write.bytes.buffer,write.bytes.byteOffset,write.bytes.byteLength).getUint32(12,true));
  assert.deepEqual(emissionIds,[0,0,0],'canceled encoded step does not advance emission sequence');
  simulation.dispose();
  assert.ok(mock.buffers.every(buffer=>buffer.destroyCount===1));
});

test('aggregate caps refuse the whole selected scene before the first GPU allocation',async()=>{
  for(const options of [
    {maxEmitters:1},
    {maxTotalParticles:4},
    {maxTotalBufferBytes:100},
  ]){
    const mock=createMockDevice();
    const scene=await sceneFor(mock,documentFixture(),options);
    assert.equal(scene.status,'fallback');
    assert.match(scene.reason??'',/over limit/);
    assert.equal(scene.bindings.length,0);
    assert.equal(mock.buffers.length,0);
    assert.equal(mock.submissions.length,0);
    scene.dispose();
  }
});

test('partial second-emitter pipeline failure rolls back every previous and candidate resource',async()=>{
  const mock=createMockDevice({failPipelineAt:4});
  const scene=await sceneFor(mock);
  assert.equal(scene.status,'fallback');
  assert.match(scene.reason??'',/injected pipeline failure/);
  assert.equal(scene.bindings.length,0);
  assert.equal(mock.buffers.length,6);
  assert.ok(mock.buffers.every(buffer=>buffer.destroyCount===1));
  assert.equal(mock.scopes.length,0);
  scene.dispose();
});

test('device loss hides bindings, disables stepping, and still allows complete idempotent cleanup',async()=>{
  const mock=createMockDevice();
  const scene=await sceneFor(mock);
  mock.lose();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(scene.status,'device-lost');
  assert.deepEqual(scene.bindings,[]);
  assert.equal(scene.updateFrame().mode,'fallback');
  assert.throws(()=>scene.step(0,new Map()),/GPU device was lost/);
  scene.dispose();
  assert.ok(mock.buffers.every(buffer=>buffer.destroyCount===1));
});
