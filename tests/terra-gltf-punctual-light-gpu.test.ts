import assert from 'node:assert/strict';
import test from 'node:test';
import {
  TERRA_GLTF_PUNCTUAL_LIGHT_GPU_HEADER_BYTES as HEADER,
  TERRA_GLTF_PUNCTUAL_LIGHT_GPU_RECORD_BYTES as RECORD,
  TERRA_GLTF_PUNCTUAL_LIGHT_GPU_LAYOUT_VERSION as VERSION,
  prepareGltfPunctualLightGpuData,
  validateTerraGltfPunctualLightGpuCapacity,
  TerraGltfPunctualLightGpuError,
  createGltfPunctualLightGpuBuffer,
} from '../src/terra/gltf/lighting/gltf-punctual-light-gpu.ts';

const ext = 'KHR_lights_punctual';
function matrix(x=0,y=0,z=0): number[] {
  return [1,0,0,0, 0,1,0,0, 0,0,1,0, x,y,z,1];
}
const document = {
  extensionsUsed: [ext],
  extensions: { [ext]: { lights: [
    { type: 'directional', color: [0.8,0.6,0.4], intensity: 2 },
    { type: 'point', color: [0.2,0.4,0.6], intensity: 3, range: 8 },
    { type: 'spot', color: [1,0.5,0.25], intensity: 4, range: 12,
      spot: { innerConeAngle: 0.2, outerConeAngle: 0.7 } },
  ] } },
  nodes: [
    { extensions: { [ext]: { light: 0 } } },
    { extensions: { [ext]: { light: 1 } } },
    { extensions: { [ext]: { light: 2 } } },
  ],
};
const spotRotation = [0,0,-1,0, 0,1,0,0, 1,0,0,0, 5,6,7,1];

test('packs glTF light instances into versioned aligned records without truncation', () => {
  const prepared = prepareGltfPunctualLightGpuData(document, [matrix(), matrix(2,3,4), spotRotation], 4);
  assert.equal(prepared.capacity, 4);
  assert.equal(prepared.lightCount, 3);
  assert.equal(prepared.byteLength, HEADER + 4 * RECORD);
  const words = new Uint32Array(prepared.data.buffer);
  const floats = new Float32Array(prepared.data.buffer);
  assert.deepEqual(Array.from(words.slice(0,4)), [3,4,VERSION,0]);
  const base = (i: number) => HEADER / 4 + i * RECORD / 4;
  const a=base(0), b=base(1), c=base(2), d=base(3);
  assert.deepEqual(Array.from(floats.slice(a,a+12)), [0,0,0,0, 0,0,-1,0, Math.fround(0.8),Math.fround(0.6),Math.fround(0.4),2]);
  assert.deepEqual(Array.from(words.slice(a+12,a+16)), [0,0,0,0]);
  assert.deepEqual(Array.from(floats.slice(b,b+12)), [2,3,4,8, 0,0,0,0, Math.fround(0.2),Math.fround(0.4),Math.fround(0.6),3]);
  assert.deepEqual(Array.from(words.slice(b+12,b+16)), [1,0,0,0]);
  assert.deepEqual(Array.from(floats.slice(c,c+12)), [5,6,7,12, -1,0,0,Math.fround(0.2), 1,0.5,0.25,4]);
  assert.deepEqual(Array.from(words.slice(c+12,c+16)), [2,0,0,0]);
  assert.equal(floats[c+16], Math.fround(0.7));
  assert.ok(Array.from(new Uint8Array(prepared.data.buffer, HEADER+3*RECORD, RECORD)).every((v)=>v===0));
  assert.throws(()=>prepareGltfPunctualLightGpuData(document,[matrix(),matrix(),spotRotation],2), /refusing to truncate/);
});

test('capacity preflight includes header, storage binding and device limits', () => {
  assert.deepEqual(validateTerraGltfPunctualLightGpuCapacity(2, {
    maxBufferSize: 4096, maxStorageBufferBindingSize: 4096, maxStorageBuffersPerShaderStage: 1,
  }), { count: 2, byteLength: HEADER + 2*RECORD });
  assert.throws(()=>validateTerraGltfPunctualLightGpuCapacity(3, {
    maxBufferSize: HEADER+2*RECORD, maxStorageBufferBindingSize: 4096, maxStorageBuffersPerShaderStage: 1,
  }), /exceeds device/);
  assert.throws(()=>validateTerraGltfPunctualLightGpuCapacity(1, {
    maxBufferSize: 4096, maxStorageBufferBindingSize: 4096, maxStorageBuffersPerShaderStage: 0,
  }), /positive safe integer/);
  assert.throws(()=>validateTerraGltfPunctualLightGpuCapacity(-1, {
    maxBufferSize: 4096, maxStorageBufferBindingSize: 4096, maxStorageBuffersPerShaderStage: 1,
  }), TerraGltfPunctualLightGpuError);
});

test('rejects unsupported required extension, missing matrices, invalid transforms and f32-unrepresentable values', () => {
  assert.throws(()=>prepareGltfPunctualLightGpuData({
    ...document, extensionsUsed: [ext,'EXT_unknown'], extensionsRequired:['EXT_unknown'],
  }, [matrix(),matrix(),spotRotation]), /unsupported/);
  assert.throws(()=>prepareGltfPunctualLightGpuData(document,[matrix()],3), /Missing precomputed world matrix/);
  const shear=matrix(); shear[4]=0.5;
  assert.throws(()=>prepareGltfPunctualLightGpuData(document,[shear,matrix(),spotRotation],3), /shear/);
  const huge={ extensionsUsed:[ext], extensions:{[ext]:{lights:[{type:'point',intensity:1e25}]}},
    nodes:[{extensions:{[ext]:{light:0}}}] };
  assert.throws(()=>prepareGltfPunctualLightGpuData(huge,[matrix()]), /numeric range/);
  const tinyRange={ extensionsUsed:[ext], extensions:{[ext]:{lights:[{type:'point',range:1e-40}]}},
    nodes:[{extensions:{[ext]:{light:0}}}] };
  assert.throws(()=>prepareGltfPunctualLightGpuData(tinyRange,[matrix()]), /positive-normal/);
});

function mockDevice() {
  let pendingLossResolve!: (info: GPUDeviceLostInfo)=>void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve)=>{ pendingLossResolve=resolve; });
  const stack: string[]=[];
  const writes: Uint8Array[]=[];
  let destroyed=0, fenceResolve!: ()=>void;
  let fence = Promise.resolve();
  const buffer = {
    destroy(){ destroyed++; },
    mapAsync: async()=>{}, getMappedRange:()=>new ArrayBuffer(0), unmap(){},
  } as unknown as GPUBuffer;
  const device = {
    limits: { maxBufferSize: 65536, maxStorageBufferBindingSize: 65536, maxStorageBuffersPerShaderStage: 4 },
    queue: {
      writeBuffer(_buffer: GPUBuffer, _offset: number, data: Uint8Array){ writes.push(new Uint8Array(data)); },
      onSubmittedWorkDone(){ return fence; },
    },
    lost,
    pushErrorScope(kind: string){ stack.push(kind); },
    popErrorScope(){ assert.ok(stack.length>0); stack.pop(); return Promise.resolve(null); },
    createBuffer(){ return buffer; },
    __resolveLoss(info: GPUDeviceLostInfo){ pendingLossResolve(info); },
    __deferFence(){ fence = new Promise<void>((resolve)=>{ fenceResolve=resolve; }); },
    __finishFence(){ fenceResolve(); },
    __stack: stack, __writes: writes, __destroyed: ()=>destroyed,
  } as unknown as GPUDevice & {
    __resolveLoss(info: GPUDeviceLostInfo):void; __deferFence():void; __finishFence():void;
    __stack:string[]; __writes:Uint8Array[]; __destroyed():number;
  };
  return device;
}

test('GPU buffer creation scopes balance, updates are transactional, dispose waits and is idempotent', async () => {
  const device=mockDevice();
  const resource=await createGltfPunctualLightGpuBuffer(device,document,[matrix(),matrix(2,3,4),spotRotation],{capacity:4});
  assert.equal(resource.status,'ready');
  assert.equal(resource.lightCount,3);
  assert.deepEqual(device.__stack,[]);
  const first=device.__writes.length;
  assert.throws(()=>resource.update(document,[matrix()]), /Missing precomputed world matrix/);
  assert.equal(resource.lightCount,3);
  assert.equal(device.__writes.length,first);
  const empty={};
  assert.equal(resource.update(empty,[]),0);
  assert.equal(resource.lightCount,0);
  device.__deferFence();
  let done=false;
  const disposing=resource.dispose().then(()=>{done=true;});
  await Promise.resolve();
  assert.equal(done,false);
  device.__finishFence();
  await disposing;
  await resource.dispose();
  assert.equal(done,true);
  assert.equal(device.__destroyed(),1);
  assert.equal(resource.status,'disposed');
});

test('device loss and explicit device destruction prevent later updates', async () => {
  const device=mockDevice();
  const resource=await createGltfPunctualLightGpuBuffer(device,{},[],{capacity:0});
  device.__resolveLoss({reason:'destroyed',message:'destroyed by fixture'} as GPUDeviceLostInfo);
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(resource.status,'device-lost');
  assert.throws(()=>resource.update({},[]),/status is device-lost/);
  await resource.dispose();
});
