import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraMorphPickOwner, type TerraMorphPickDraw } from '../src/terra/renderer/static/static-renderer-morph-picking.ts';
import { createStaticRendererGpuLifetime } from '../src/terra/renderer/static/static-renderer-gpu-lifetime.ts';

const global = globalThis as unknown as Record<string, unknown>;
global.GPUBufferUsage ??= { MAP_READ:1, COPY_SRC:4, COPY_DST:8, INDEX:16, VERTEX:32, UNIFORM:64, INDIRECT:256 };
global.GPUTextureUsage ??= { COPY_SRC:1, RENDER_ATTACHMENT:16 };
global.GPUShaderStage ??= { VERTEX:1, FRAGMENT:2 };
global.GPUMapMode ??= { READ:1 };

function deferred<T>() {
  let resolve!: (value:T)=>void, reject!: (reason:unknown)=>void;
  const promise = new Promise<T>((yes,no)=>{resolve=yes;reject=no;});
  return {promise,resolve,reject};
}
const ID = new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function harness() {
  const events:string[] = [], textures:any[] = [], buffers:any[] = [];
  const lost=deferred<GPUDeviceLostInfo>(), fence=deferred<void>();
  const stagingData = new ArrayBuffer(576);
  let resultId=0;
  class Buffer {
    size:number; usage:number; destroyed=false; mapState='unmapped'; data:ArrayBuffer;
    constructor(desc:any) { this.size=desc.size;this.usage=desc.usage;this.data=this.size===576?stagingData:new ArrayBuffer(this.size);buffers.push(this); }
    async mapAsync() { events.push('map');this.mapState='mapped'; }
    getMappedRange() { return this.data; }
    unmap() { this.mapState='unmapped'; }
    destroy() { this.destroyed=true;events.push('destroy'); }
  }
  const device:any = {
    lost:lost.promise, limits:{ minUniformBufferOffsetAlignment:256, maxBufferSize:1<<20, maxUniformBufferBindingSize:65536 },
    pushErrorScope(){}, popErrorScope:async()=>null,
    createTexture(desc:any){const obj={desc,destroyed:false,createView(){return {};},destroy(){this.destroyed=true;events.push('destroy');}};textures.push(obj);return obj;},
    createBuffer(desc:any){return new Buffer(desc);}, createShaderModule(desc:any){return desc;},
    createBindGroupLayout:()=>({}),createPipelineLayout:()=>({}),
    createRenderPipeline(desc:any){ events.push('pipeline:'+desc.primitive.cullMode+':'+desc.depthStencil.depthCompare+':'+desc.depthStencil.format);return {};},
    createBindGroup:()=>({}),
    createCommandEncoder(){
      events.push('encoder');const copies:Array<()=>void>=[];
      return {beginRenderPass(){return {setPipeline(){},setBindGroup(){},setVertexBuffer(){},setIndexBuffer(){},
        drawIndexedIndirect(_gate:any){events.push('drawIndirect');},end(){events.push('end');}};},
        copyTextureToBuffer(_src:any,dst:any){copies.push(()=>new DataView(dst.buffer.data).setUint32(0,resultId,true));},
        copyBufferToBuffer(src:any,offset:number,dst:any,dstOffset:number,size:number){copies.push(()=>new Uint8Array(dst.data,dstOffset,size).set(new Uint8Array(src.data,offset,size)));},
        finish(){return {copies};},
      };
    },
    queue:{
      writeBuffer(){events.push('uniformWrite');},
      submit(commands:any[]){events.push('submit');for(const command of commands)for(const copy of command.copies)copy();},
      onSubmittedWorkDone(){events.push('fence');return fence.promise;},
    },
  };
  function draw(id:number, gateOk=true):TerraMorphPickDraw {
    const positions=new Buffer({size:48,usage:32}),index=new Buffer({size:12,usage:16}),gate=new Buffer({size:20,usage:256|4});
    new Uint32Array(gate.data).set([3,gateOk?1:0,0,0,0]);
    return {objectId:id,positions:positions as any,index:index as any,gateBuffer:gate as any,vertexCount:3,indexCount:3,modelMatrix:ID};
  }
  return {device,events,textures,buffers,lost,fence,draw,setId:(id:number)=>{resultId=id;}};
}
function request(draws:TerraMorphPickDraw[],isCurrent=()=>true) {
  return {viewProjection:ID,pixelX:3,pixelY:2,viewportWidth:7,viewportHeight:5,draws,isCurrent};
}

test('committed buffers draw indirectly and copy gates before returning; result identity is snapshotted', async()=>{
  const h=harness(), owner=await createTerraMorphPickOwner(h.device), a=h.draw(11), b=h.draw(12);
  h.setId(12);
  const pending=owner.pick(request([a,b]));
  assert.ok(h.events.includes('submit'), 'submit occurs synchronously before returning');
  assert.equal(h.events.filter(e=>e==='drawIndirect').length,2);
  assert.ok(h.events.includes('pipeline:none:less:depth24plus'));
  assert.equal((await owner.pick(request([a]))).state,'unavailable');
  (b as {objectId:number}).objectId=99;
  const disposing=owner.dispose();
  assert.ok(h.textures.every(t=>!t.destroyed), 'resources remain alive before fence');
  h.fence.resolve();
  assert.equal((await pending).state,'stale', 'dispose invalidates pending result');
  await disposing;
  assert.ok(h.textures.every(t=>t.destroyed));
});

test('valid gate returns hit and invalid gate cannot masquerade as a miss',async()=>{
  for(const valid of [true,false]){
    const h=harness(), owner=await createTerraMorphPickOwner(h.device), draw=h.draw(7,valid);
    h.setId(valid?7:0);
    const pending=owner.pick(request([draw]));
    (draw as {indexCount:number}).indexCount=9;
    h.fence.resolve();
    const result=await pending;
    if(valid) assert.deepEqual(result,{state:'hit',objectId:7});
    else {assert.equal(result.state,'unavailable');assert.match((result as any).reason,/gate/);}
    await owner.dispose();
  }
});

test('stale frame and device loss return without publishing an ID',async()=>{
  const h=harness(),owner=await createTerraMorphPickOwner(h.device);let current=true;
  const pending=owner.pick(request([h.draw(1)],()=>current));current=false;h.fence.resolve();
  assert.equal((await pending).state,'stale');await owner.dispose();
  const h2=harness(),owner2=await createTerraMorphPickOwner(h2.device),pending2=owner2.pick(request([h2.draw(2)]));
  h2.lost.resolve({reason:'unknown',message:'lost'} as GPUDeviceLostInfo);
  assert.equal((await pending2).state,'unavailable');await owner2.dispose();
});

test('rejected fence retains resources until device loss',async()=>{
  const h=harness(),owner=await createTerraMorphPickOwner(h.device),pending=owner.pick(request([h.draw(1)]));
  const disposal=owner.dispose();h.fence.reject(new Error('fence failed'));
  await Promise.resolve();await Promise.resolve();
  assert.ok(h.textures.every(texture=>!texture.destroyed), 'rejected fence is not completion');
  h.lost.resolve({reason:'unknown',message:'lost'} as GPUDeviceLostInfo);
  assert.equal((await pending).state,'unavailable');await disposal;
  assert.ok(h.textures.every(texture=>texture.destroyed));
});

test('morph pixel pick resumes after a later renderer fence confirms the draw', async (t) => {
  const h = harness();
  t.after(() => h.lost.resolve({ reason: 'unknown', message: 'lost' } as GPUDeviceLostInfo));
  const lifetime = createStaticRendererGpuLifetime(h.device);
  const owner = await createTerraMorphPickOwner(h.device, lifetime);
  h.setId(7);
  const pending = owner.pick(request([h.draw(7)]));
  h.fence.reject(new Error('fence failed'));
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(h.events.includes('map'), false);
  assert.ok(h.textures.every(texture => !texture.destroyed));

  h.device.queue.onSubmittedWorkDone = () => Promise.resolve();
  assert.equal(await lifetime.waitForQueue(), 'completed');
  assert.deepEqual(await pending, { state: 'hit', objectId: 7 });
  await owner.dispose();
  assert.ok(h.textures.every(texture => texture.destroyed));
});

test('extreme uniform alignment fails the hard cap before allocating',async()=>{
  const h=harness();h.device.limits.minUniformBufferOffsetAlignment=131072;
  h.device.limits.maxBufferSize=1<<28;
  await assert.rejects(createTerraMorphPickOwner(h.device),/exceed device limits/);
  assert.equal(h.textures.length,0);assert.equal(h.buffers.length,0);
});

test('invalid inputs and draw IDs fail before submission',async()=>{
  const h=harness(),owner=await createTerraMorphPickOwner(h.device),a=h.draw(1),b=h.draw(1);
  assert.equal((await owner.pick(request([a,b]))).state,'unavailable');
  assert.ok(!h.events.includes('submit'));await owner.dispose();
});
