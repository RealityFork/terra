import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';
import { snapshotTerraProgrammaticScene } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { prepareAttributeAwareLods, AttributeAwareLodUnsupportedTopologyError } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { repackAttributeAwareMultiUvLodSet } from '../src/terra/geometry/attribute-aware-multi-uv-lod.ts';
import { uv0UnderUv1LodGpuFixture } from './terra-public-uv0-under-uv1-lod-fixture.ts';
import { ViewerAttributeAwareLodWorkerClient, ViewerAttributeAwareLodWorkerUnsupportedTopologyError, ViewerAttributeAwareLodWorkerWorkBudgetExceededError, type ViewerAttributeAwareLodWorkerLike } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-worker.ts';
import {
  createTerraStaticRendererGpuLodScene,
  type TerraStaticGpuLodBuildInput,
  type TerraStaticGpuLodFactories,
} from '../src/terra/renderer/static/static-renderer-gpu-lod-scene.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';
import { quantizedGridGlb } from './terra-quantized-lod-fixture.ts';
import { quantizedTangentGpuFixture } from './terra-public-quantized-tangent-fixture.ts';
import { buildMixedSmallPrimitiveGlb, buildMultiMaterialPrimitiveGlb } from './terra-attribute-aware-lod-multi-primitive-fixture.ts';

function fixture(bytes = buildSharedAttributeAwareLodGlb(), quantized = false, uv1 = false) {
  const parsed = parseStaticSceneGLB(bytes, undefined, { textureHandling: 'external',
    ...(uv1 ? { textureTransformHandling:'external' as const, punctualLightsHandling:'external' as const } : {}),
    ...(quantized ? { meshQuantizationHandling: 'decode' as const } : {}) });
  const originalDocument = parseGLB(bytes).json;
  const document = quantized ? { ...originalDocument,
    extensionsUsed: Array.isArray(originalDocument.extensionsUsed) ? originalDocument.extensionsUsed.filter(name => name !== 'KHR_mesh_quantization') : [],
    extensionsRequired: Array.isArray(originalDocument.extensionsRequired) ? originalDocument.extensionsRequired.filter(name => name !== 'KHR_mesh_quantization') : [],
  } : originalDocument;
  const materials = resolveGltfMaterialDescriptors(document, Array.isArray(document.textures) ? document.textures.length : 0,
    uv1 ? { textureTransformHandling:'external', punctualLightsHandling:'external' } : {});
  const geometry = new Map(parsed.primitives.map(primitive => [primitive, {
    vertexBuffer: { size: (primitive.normals === null ? primitive.indices.length : primitive.positions.length / 3) * 64, usage: 32 } as GPUBuffer,
    indexBuffer: { size: primitive.indices.byteLength, usage: 16 } as GPUBuffer,
  }]));
  const materialIdentities = parsed.primitives.map(() => ({}));
  const draws = parsed.scene.meshInstances.flatMap(instance => parsed.primitives
    .filter(primitive => primitive.meshIndex === instance.meshIndex)
    .map(primitive => ({
      identity: {}, primitive, node: instance.node, instanceIdentity: instance,
      materialIdentity: materialIdentities[primitive.materialIndex ?? 0]!,
      ...geometry.get(primitive)!, indexCount: primitive.indices.length, doubleSided: false,
    })));
  const matrix = new Float32Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  let current = true;
  const input: TerraStaticGpuLodBuildInput = {
    parsed, materials, draws, width: 640, height: 480, initialClipFromWorld: matrix,
    sceneGeneration: 1, maxGpuBytes: 1024 * 1024, isCurrent: () => current,
  };
  const released: string[] = [];
  let finishDispose!: () => void;
  const disposeFence = new Promise<void>(resolve => { finishDispose = resolve; });
  const factories = {
    createWorker: () => ({
      async prepare(source: any, options: any) {
        const prepared = prepareAttributeAwareLods(source, options);
        const repacked = source.attributes.TEXCOORD_1 ? repackAttributeAwareMultiUvLodSet(prepared).map(level =>
          ({ ...level.geometry, sourceLevelIndex:level.levelIndex, geometryIdentity:prepared.levels[level.levelIndex], texcoord1Stream:level.texcoord1Stream }))
          : repackAttributeAwareLodSetForViewer(prepared);
        return { prepared, repacked, byteSize: 0, release() { released.push('result'); } };
      },
      dispose() { released.push('worker'); },
    }),
    createCache: () => ({
      async acquire(levels: readonly any[]) {
        return {
          levels: levels.map(level => ({
            sourceLevelIndex: level.sourceLevelIndex, geometryIdentity: level.geometryIdentity,
            vertexBuffer: { size: level.vertices.byteLength, usage: 32 } as GPUBuffer,
            ...(level.texcoord1Stream ? { uv1VertexBuffer:{ size:level.texcoord1Stream.byteLength, usage:32 } as GPUBuffer,
              uv1VertexCount:level.texcoord1Stream.length / 2 } : {}),
            indexBuffer: { size: level.indices.byteLength, usage: 16 } as GPUBuffer,
            indexCount: level.indexCount, triangleCount: level.triangleCount,
            objectSpaceErrorBound: level.objectSpaceErrorBound,
          })),
          byteSize: 1, release() { released.push('lease'); },
        };
      },
      dispose() { released.push('cache'); },
    }),
    createOwner: async (_device: GPUDevice, build: any) => ({
      sceneIdentity: build.sceneIdentity, sceneGeneration: build.sceneGeneration,
      async dispose() { released.push('owner-start'); await disposeFence; released.push('owner-end'); },
    }),
  } as unknown as TerraStaticGpuLodFactories;
  return { input, draws, factories, released, finishDispose, setCurrent(value: boolean) { current = value; } };
}
const device = {} as GPUDevice;

function manyInstanceGlb(count: number): Uint8Array {
  const source = parseGLB(buildSharedAttributeAwareLodGlb());
  assert.ok(source.bin);
  const json = structuredClone(source.json) as Record<string, any>;
  json.nodes = Array.from({ length: count }, (_, index) => ({ mesh: 0, translation: [index % 20, 0, -20] }));
  json.scenes = [{ nodes: Array.from({ length: count }, (_, index) => index) }];
  json.scene = 0;
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const jsonSize = Math.ceil(encoded.length / 4) * 4;
  const output = new Uint8Array(28 + jsonSize + source.bin.length);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, output.length, true);
  view.setUint32(12, jsonSize, true); view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonSize); output.set(encoded, 20);
  view.setUint32(20 + jsonSize, source.bin.length, true); view.setUint32(24 + jsonSize, 0x004e4942, true);
  output.set(source.bin, 28 + jsonSize);
  return output;
}


test('canonical programmatic snapshot retains shared geometry, mirrored instances and source-only neighbour', async (t) => {
  const old = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable:true, value:{ VERTEX:32, INDEX:16 } });
  t.after(() => { if (old) Object.defineProperty(globalThis, 'GPUBufferUsage', old); else Reflect.deleteProperty(globalThis, 'GPUBufferUsage'); });
  const positions = new Float32Array(9 * 9 * 3), normals = new Float32Array(positions.length), triangles: number[] = [];
  for (let y = 0; y < 9; y++) for (let x = 0; x < 9; x++) {
    const i = (y * 9 + x) * 3; positions[i] = x; positions[i + 1] = y; normals[i + 2] = 1;
    if (x < 8 && y < 8) { const a = y * 9 + x; triangles.push(a, a + 1, a + 9, a + 1, a + 10, a + 9); }
  }
  const grid = { positions, normals, indices: new Uint32Array(triangles) };
  const first=new Node('first'), second=new Node('mirrored'), third=new Node('source');
  second.setLocalMatrix(new Float32Array([-1,0,0,0,0,1,0,0,0,0,1,0,2,0,0,1]));
  const programmatic = { roots:[first,second,third],
    meshes:[{positions:grid.positions,normals:grid.normals,indices:grid.indices},
      {positions:new Float32Array([0,0,0,1,0,0,0,1,0]),normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])}],
    materials:[{}, {doubleSided:true}],
    meshBindings:[{node:first,meshIndex:0,materialIndex:0},{node:second,meshIndex:0,materialIndex:1},{node:third,meshIndex:1,materialIndex:0}],lights:[] };
  const snapshot=snapshotTerraProgrammaticScene(programmatic);
  const parsed=snapshot.parsed, materialIds=[{},{}];
  const geometries=new Map<Float32Array,{vertexBuffer:GPUBuffer;indexBuffer:GPUBuffer}>();
  for(const primitive of parsed.primitives) if(!geometries.has(primitive.positions)) geometries.set(primitive.positions,{
    vertexBuffer:{size:primitive.positions.length/3*64,usage:32} as GPUBuffer,
    indexBuffer:{size:primitive.indices.byteLength,usage:16} as GPUBuffer,
  });
  const draws=parsed.scene.meshInstances.map(instance=>{
    const primitive=parsed.primitives.find(value=>value.meshIndex===instance.meshIndex)!;
    return {identity:{},primitive,node:instance.node,instanceIdentity:instance,materialIdentity:materialIds[primitive.materialIndex!]!,
      ...geometries.get(primitive.positions)!,indexCount:primitive.indices.length,doubleSided:parsed.materials[primitive.materialIndex!]!.doubleSided};
  });
  assert.equal(draws[0]!.vertexBuffer,draws[1]!.vertexBuffer);
  const env=fixture();
  const build={...env.input,parsed,materials:snapshot.materials,draws, trustedProgrammaticGeometry:true as const};
  let prepares=0, acquisitions=0;
  const factories:TerraStaticGpuLodFactories={...env.factories,
    createWorker() { const worker=env.factories.createWorker(); return {...worker, async prepare(source,options) { prepares++; return worker.prepare(source,options); }}; },
    createCache(device,limit) { const cache=env.factories.createCache(device,limit); return {...cache, async acquire(levels) { acquisitions++; return cache.acquire(levels); }}; }};
  const budget=await createTerraStaticRendererGpuLodScene(device,{...build,maxGpuBytes:1},env.factories);
  assert.equal(budget.state,'fallback');assert.match(budget.state==='fallback'?budget.reason:'',/budget/i);
  env.released.length=0;
  const result=await createTerraStaticRendererGpuLodScene(device,build,factories);
  assert.equal(result.state,'ready',result.state==='fallback'?result.reason:'');
  assert.equal(prepares,1,'same snapshot geometry is simplified once across materials');
  assert.equal(acquisitions,1,'reduced GPU geometry has one lease across materials');
  if(result.state!=='ready')return;
  assert.equal(result.adapter.buildInput.groups.length,3);
  assert.equal(result.adapter.groupDoubleSided.filter(Boolean).length,1);
  assert.ok(result.adapter.buildInput.groups.some(group => group.instances.some(instance => instance.worldMatrix[0]! < 0)), 'mirrored snapshot reaches selection');
  assert.equal(result.adapter.buildInput.groups.filter(group=>group.levels.length===1).length,1);
  assert.equal(result.validateCurrent(draws),undefined);
  second.setLocalMatrix(new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,100,0,0,1]));
  programmatic.meshes[0]!.positions[0]=999;
  assert.equal(result.validateCurrent(draws),undefined,'external mutations do not change snapshot');
  const changed=draws.map((draw,i)=>i===0?{...draw,vertexBuffer:{size:draw.vertexBuffer.size,usage:32} as GPUBuffer}:draw);
  assert.match(result.validateCurrent(changed) ?? '',/source draw changed/);
  const disposing=result.dispose();await new Promise<void>(resolve=>setImmediate(resolve));
  assert.ok(env.released.includes('owner-start'));assert.ok(!env.released.includes('owner-end'));
  assert.ok(!env.released.includes('lease'),'leases survive owner fence');
  env.finishDispose();await disposing;
  assert.ok(env.released.indexOf('owner-end')<env.released.indexOf('lease'));
  assert.equal(env.released.filter(event=>event==='lease').length,1);
  assert.equal(env.released.filter(event=>event==='result').length,1);

  prepares=0; acquisitions=0;
  const gi=await createTerraStaticRendererGpuLodScene(device,{...build,giReducedLevels:true},factories);
  assert.equal(gi.state,'ready',gi.state==='fallback'?gi.reason:'');
  if(gi.state!=='ready')return;
  assert.equal(prepares,1); assert.equal(acquisitions,1);
  assert.equal(gi.giReducedGeometry?.length,2);
  assert.equal(gi.giReducedGeometry![0]!.vertices,gi.giReducedGeometry![1]!.vertices);
  assert.notEqual(gi.giReducedGeometry![0]!.drawIdentity,gi.giReducedGeometry![1]!.drawIdentity);
  assert.notEqual(gi.giReducedGeometry![0]!.materialIdentity,gi.giReducedGeometry![1]!.materialIdentity);
  await gi.dispose();

  prepares=0; acquisitions=0;
  const untrusted=await createTerraStaticRendererGpuLodScene(device,{...build,trustedProgrammaticGeometry:undefined},factories);
  assert.equal(untrusted.state,'ready',untrusted.state==='fallback'?untrusted.reason:'');
  assert.equal(prepares,2,'untrusted scene does not reuse preparations');
  assert.equal(acquisitions,2);
  if(untrusted.state==='ready')await untrusted.dispose();

  const changedMaterial={...snapshot.materials.materials[1]!,
    parameters:{...snapshot.materials.materials[1]!.parameters,alphaMode:'BLEND' as const}};
  const changedMaterials={...snapshot.materials,materials:[snapshot.materials.materials[0]!,changedMaterial]};
  prepares=0; acquisitions=0; env.released.length=0;
  const rejected=await createTerraStaticRendererGpuLodScene(device,{...build,materials:changedMaterials},factories);
  assert.equal(rejected.state,'fallback');
  assert.match(rejected.state==='fallback'?rejected.reason:'',/non-opaque-material/);
  assert.equal(prepares,1,'second material is independently validated before reuse');
  assert.equal(env.released.filter(event=>event==='lease').length,1);
  assert.equal(env.released.filter(event=>event==='result').length,1);

  // Identical values in two caller meshes are detached into distinct snapshot identities.
  const distinct=snapshotTerraProgrammaticScene({roots:[first,second],meshes:[grid,grid],materials:[{},{}],
    meshBindings:[{node:first,meshIndex:0,materialIndex:0},{node:second,meshIndex:1,materialIndex:1}],lights:[]});
  const distinctDraws=distinct.parsed.scene.meshInstances.map(instance=>{
    const primitive=distinct.parsed.primitives.find(value=>value.meshIndex===instance.meshIndex)!;
    return {identity:{},primitive,node:instance.node,instanceIdentity:instance,materialIdentity:{},
      vertexBuffer:{size:primitive.positions.length/3*64,usage:32} as GPUBuffer,
      indexBuffer:{size:primitive.indices.byteLength,usage:16} as GPUBuffer,
      indexCount:primitive.indices.length,doubleSided:false};
  });
  prepares=0; acquisitions=0;
  const separate=await createTerraStaticRendererGpuLodScene(device,{...build,parsed:distinct.parsed,materials:distinct.materials,draws:distinctDraws},factories);
  assert.equal(separate.state,'ready',separate.state==='fallback'?separate.reason:'');
  assert.equal(prepares,2,'equal-valued distinct meshes are not merged');
  assert.equal(acquisitions,2);
  if(separate.state==='ready')await separate.dispose();
});

test('GI preparation limits selector levels and snapshots per-instance reduced geometry before owner creation', async () => {
  const env=fixture(), requests:number[][]=[];
  const originalWorker=env.factories.createWorker;
  const factories={...env.factories,createWorker:()=>{
    const worker=originalWorker();
    return {...worker,async prepare(source:any,options:any){requests.push([...options.targetTriangleCounts]);return worker.prepare(source,options);}};
  }};
  const result=await createTerraStaticRendererGpuLodScene(device,{...env.input,giReducedLevels:true},factories);
  assert.equal(result.state,'ready',result.state==='fallback'?result.reason:'');if(result.state!=='ready')return;
  assert.ok(requests.length>0 && requests.every(targets=>targets.length===1));
  assert.ok(result.adapter.buildInput.groups.every(group=>group.levels.length<=2));
  const reduced=result.giReducedGeometry!;
  assert.equal(reduced.length,env.draws.length);
  assert.equal(reduced[0]!.vertices,reduced[1]!.vertices,'shared primitive owns one detached reduced snapshot');
  for(let i=0;i<reduced.length;i++){
    assert.equal(reduced[i]!.drawIdentity,env.draws[i]!.identity);
    assert.equal(reduced[i]!.instanceIdentity,env.draws[i]!.instanceIdentity);
    assert.equal(reduced[i]!.materialIdentity,env.draws[i]!.materialIdentity);
    assert.equal(reduced[i]!.levelIndex,1);
    assert.deepEqual([...reduced[i]!.worldMatrix],[...env.draws[i]!.node.worldMatrix]);
  }
  assert.equal(result.validateCurrent(env.draws),undefined);
  const pending=result.dispose();await new Promise<void>(resolve=>setImmediate(resolve));
  assert.ok(!env.released.includes('lease'),'reduced owner remains alive through retirement fence');
  env.finishDispose();await pending;
  const small=fixture();
  const rejected=await createTerraStaticRendererGpuLodScene(device,{...small.input,giReducedLevels:true,maxGpuLodCpuSnapshotBytes:1},small.factories);
  assert.equal(rejected.state,'fallback');assert.match(rejected.state==='fallback'?rejected.reason:'',/snapshot.*budget/i);
});

test('GI preparation preserves mixed source-only neighbours and rejects unsupported UV1', async () => {
  const env=fixture(buildMixedSmallPrimitiveGlb());
  const result=await createTerraStaticRendererGpuLodScene(device,{...env.input,giReducedLevels:true},env.factories);
  assert.equal(result.state,'ready',result.state==='fallback'?result.reason:'');if(result.state!=='ready')return;
  assert.equal(result.adapter.buildInput.groups.length,2);
  assert.ok(result.adapter.buildInput.groups.every(group=>group.levels.length<=2));
  assert.equal(result.adapter.buildInput.groups.filter(group=>group.levels.length===1).length,1);
  assert.equal(result.giReducedGeometry!.length,2);
  assert.ok(result.giReducedGeometry!.every(item=>item.primitiveIdentity.indices.length>3 && item.levelIndex===1));
  assert.notEqual(result.giReducedGeometry![0]!.worldMatrix[14],result.giReducedGeometry![1]!.worldMatrix[14]);
  env.finishDispose();await result.dispose();
  const uv=fixture();
  const invalid=uv.draws.map((draw,index)=>index===0?{...draw,usesUv1:true}:draw);
  const rejected=await createTerraStaticRendererGpuLodScene(device,{...uv.input,draws:invalid,giReducedLevels:true},uv.factories);
  assert.equal(rejected.state,'fallback');assert.match(rejected.state==='fallback'?rejected.reason:'',/UV1/);
});

test('mixed UV1 and UV0 draws retain paired streams through selected LOD levels', async (t) => {
  const old = Object.getOwnPropertyDescriptor(globalThis,'GPUBufferUsage');
  Object.defineProperty(globalThis,'GPUBufferUsage',{configurable:true,value:{VERTEX:32,INDEX:16}});
  t.after(() => { if (old) Object.defineProperty(globalThis,'GPUBufferUsage',old); else Reflect.deleteProperty(globalThis,'GPUBufferUsage'); });
  for (const control of ['base-uv1','occlusion-uv1','normal-uv1'] as const) {
  const env = fixture(uv0UnderUv1LodGpuFixture(control), false, true);
  const streams = new Map<object,GPUBuffer>();
  const draws = env.draws.map(draw => {
    if (draw.primitive.materialIndex !== 0) return draw;
    let stream = streams.get(draw.primitive);
    if (!stream) { stream = {size:draw.vertexBuffer.size / 8,usage:32} as GPUBuffer; streams.set(draw.primitive,stream); }
    return { ...draw, usesUv1:true, uv1VertexBuffer:stream, uv1VertexCount:draw.vertexBuffer.size / 64 };
  });
  const result = await createTerraStaticRendererGpuLodScene(device,{ ...env.input,draws },env.factories);
  assert.equal(result.state,'ready',result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.deepEqual(result.adapter.groupUsesUv1,[true,false]);
  const [uv1,uv0] = result.adapter.buildInput.groups;
  assert.ok(uv1!.levels.length > 1 && uv1!.levels[1]!.triangleCount < uv1!.levels[0]!.triangleCount);
  assert.equal(uv1!.levels[0]!.uv1VertexBuffer,draws[0]!.uv1VertexBuffer);
  assert.ok(uv1!.levels.every(level => level.uv1VertexBuffer && level.uv1VertexCount! * 64 === level.vertexBuffer.size));
  assert.ok(uv0!.levels.every(level => !level.uv1VertexBuffer));
  assert.equal(result.validateCurrent(draws),undefined);
  const changed = draws.map((draw,i) => i === 0 ? {...draw,uv1VertexBuffer:{size:draw.vertexBuffer.size/8,usage:32} as GPUBuffer} : draw);
  assert.match(result.validateCurrent(changed) ?? '',/source draw changed/);
  env.finishDispose(); await result.dispose();
  const invalid = draws.map((draw,i) => i === 0 ? {...draw,uv1VertexBuffer:undefined} : draw);
  const failure = await createTerraStaticRendererGpuLodScene(device,{ ...env.input,draws:invalid },env.factories);
  assert.equal(failure.state,'fallback');
  }
});

test('LOD draw cap defaults to 2048 and explicitly admits a bounded 4096-instance GLB', async () => {
  const env = fixture(manyInstanceGlb(4096));
  const defaultResult = await createTerraStaticRendererGpuLodScene(device, env.input, env.factories);
  assert.equal(defaultResult.state, 'fallback');
  const invalidResult = await createTerraStaticRendererGpuLodScene(device, { ...env.input, maxDrawItems: 4097 }, env.factories);
  assert.equal(invalidResult.state, 'fallback');
  const budgetResult = await createTerraStaticRendererGpuLodScene(device,
    { ...env.input, maxDrawItems: 4096, maxGpuBytes: 1 }, env.factories);
  assert.equal(budgetResult.state, 'fallback');
  const ready = await createTerraStaticRendererGpuLodScene(device,
    { ...env.input, maxDrawItems: 4096, maxGpuBytes: 32 * 1024 * 1024 }, env.factories);
  assert.equal(ready.state, 'ready', ready.state === 'fallback' ? ready.reason : '');
  if (ready.state !== 'ready') return;
  assert.equal(ready.adapter.mapping.length, 4096);
  assert.equal(ready.validateCurrent(env.draws), undefined);
  assert.equal(ready.drawsByGroup[0]!.length, 4096);
  assert.equal(ready.drawsByGroup[0]![0]!.vertexBuffer, ready.drawsByGroup[0]![4095]!.vertexBuffer);
  env.finishDispose();
  await ready.dispose();
});

test('trusted quantized tangents enter LOD with exact decoded source values while forged inputs fall back', async () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true, value: { VERTEX: 32, INDEX: 16 } });
  try {
    for (const encoding of ['byte', 'short'] as const) {
      const exactFixture = () => {
        const bytes = quantizedTangentGpuFixture(encoding), source = parseGLB(bytes), doc = source.json as Record<string, any>;
        assert.ok(source.bin);
        const data = new DataView(source.bin.buffer, source.bin.byteOffset, source.bin.byteLength);
        for (const primitive of doc.meshes[0].primitives) {
          const n = doc.accessors[primitive.attributes.NORMAL], nv = doc.bufferViews[n.bufferView];
          for (let i = 0; i < n.count; i++) for (let c = 0; c < 3; c++)
            data.setFloat32((nv.byteOffset ?? 0) + (n.byteOffset ?? 0) + i * (nv.byteStride ?? 12) + c * 4, c === 2 ? 1 : 0, true);
          const a = doc.accessors[primitive.attributes.TANGENT], v = doc.bufferViews[a.bufferView];
          const stride = v.byteStride ?? (encoding === 'byte' ? 4 : 8);
          for (let i = 0; i < a.count; i++) for (let c = 0; c < 4; c++) {
            const value = c === 0 || c === 3 ? (encoding === 'byte' ? 127 : 32767) : 0;
            const offset = (v.byteOffset ?? 0) + (a.byteOffset ?? 0) + i * stride + c * (encoding === 'byte' ? 1 : 2);
            if (encoding === 'byte') data.setInt8(offset, value); else data.setInt16(offset, value, true);
          }
        }
        return bytes;
      };
      const env = fixture(exactFixture(), true, true);
      const inputs: Float32Array[] = [];
      const factories: TerraStaticGpuLodFactories = { ...env.factories, createWorker() {
        const worker = env.factories.createWorker();
        return { ...worker, async prepare(input, options, signal) {
          inputs.push(input.attributes.TANGENT!.slice());
          return worker.prepare(input, options, signal);
        } };
      } };
      const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
      assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
      assert.ok(inputs.length);
      const tangent = env.input.parsed.primitives[0]!.attributes.TANGENT!;
      assert.deepEqual(inputs[0], Float32Array.from(tangent.values));
      assert.ok(result.state === 'ready' && result.adapter.buildInput.groups.some(group => group.levels.length > 1));
      env.finishDispose();
      if (result.state === 'ready') await result.dispose();

      const forged = fixture(exactFixture(), true, true);
      const original = forged.input.parsed.primitives[0]!;
      const replacement = { ...original, attributes: { ...original.attributes, TANGENT: { ...original.attributes.TANGENT! } } };
      const parsed = { ...forged.input.parsed, primitives: forged.input.parsed.primitives.map(p => p === original ? replacement : p) };
      const draws = forged.input.draws.map(draw => draw.primitive === original ? { ...draw, primitive: replacement } : draw);
      const rejected = await createTerraStaticRendererGpuLodScene(device, { ...forged.input, parsed, draws }, forged.factories);
      assert.equal(rejected.state, 'fallback');
      if (rejected.state === 'fallback') assert.match(rejected.reason, /malformed-attribute/);
      const changed = fixture(exactFixture(), true, true);
      changed.input.parsed.primitives[0]!.attributes.TANGENT!.values[0] = -1;
      const stale = await createTerraStaticRendererGpuLodScene(device, changed.input, changed.factories);
      assert.equal(stale.state, 'fallback');
      if (stale.state === 'fallback') assert.match(stale.reason, /malformed-attribute/);
      const changedZero = fixture(exactFixture(), true, true);
      changedZero.input.parsed.primitives[0]!.attributes.TANGENT!.values[1] = -0;
      const staleZero = await createTerraStaticRendererGpuLodScene(device, changedZero.input, changedZero.factories);
      assert.equal(staleZero.state, 'fallback', 'signed zero changes the Float32 source bytes');
      if (staleZero.state === 'fallback') assert.match(staleZero.reason, /malformed-attribute/);
    }
  } finally { if (previous) Object.defineProperty(globalThis, 'GPUBufferUsage', previous); else Reflect.deleteProperty(globalThis, 'GPUBufferUsage'); }
});

test('quantized GLB reduces decoded geometry with nonuniform dequantization and preserved UV seams', async () => {
  const env = fixture(quantizedGridGlb(), true);
  const prepared: Array<Awaited<ReturnType<ReturnType<TerraStaticGpuLodFactories['createWorker']>['prepare']>>> = [];
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    createWorker() {
      const worker = env.factories.createWorker();
      return { ...worker, async prepare(input, options, signal) {
        const result = await worker.prepare(input, options, signal); prepared.push(result); return result;
      } };
    },
  };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.equal(prepared.length, 2);
  for (const item of prepared) {
    assert.deepEqual(item.prepared.levels.slice(1).map(level => level.requestedTargetTriangleCount),
      [229, 193, 121, 60], 'public path requests the coarse bounded ladder');
  }
  for (const [groupIndex, group] of result.adapter.buildInput.groups.entries()) {
    const primitive = env.input.parsed.primitives[groupIndex]!;
    assert.ok(group.levels.length > 1 && group.levels[1]!.triangleCount < group.levels[0]!.triangleCount);
    assert.deepEqual(prepared[groupIndex]!.prepared.levels[0]!.positions, primitive.positions);
    assert.deepEqual(prepared[groupIndex]!.prepared.levels[0]!.attributes.NORMAL, primitive.normals);
    assert.equal(group.materialBindingIdentity, env.draws[groupIndex]!.materialIdentity);
    const source = prepared[groupIndex]!.prepared.levels[0]!;
    const uv = source.attributes.TEXCOORD_0!;
    const byPosition = new Map<string, Set<string>>();
    for (let vertex = 0; vertex < source.positions.length / 3; vertex++) {
      const key = Array.from(source.positions.slice(vertex * 3, vertex * 3 + 3)).join(',');
      const values = byPosition.get(key) ?? new Set<string>();
      values.add(Array.from(uv.slice(vertex * 2, vertex * 2 + 2)).join(',')); byPosition.set(key, values);
    }
    const seams = [...byPosition].filter(([, values]) => values.size > 1);
    assert.ok(seams.length > 0, 'fixture includes coincident UV seam vertices');
    for (const level of prepared[groupIndex]!.prepared.levels.slice(1)) {
      const levelUv = level.attributes.TEXCOORD_0!;
      const retained = new Set<string>();
      for (let vertex = 0; vertex < level.positions.length / 3; vertex++) {
        retained.add(Array.from(level.positions.slice(vertex * 3, vertex * 3 + 3)).join(',') + '/' +
          Array.from(levelUv.slice(vertex * 2, vertex * 2 + 2)).join(','));
      }
      for (const [point, values] of seams) for (const value of values) assert.ok(retained.has(point + '/' + value));
    }
    for (const mapping of result.adapter.mapping.filter(item => item.groupIndex === groupIndex)) {
      const instance = group.instances[mapping.instanceIndex]!;
      const bounds = result.adapter.buildInput.clusters[mapping.clusterIndex]!.bounds;
      const matrix = instance.worldMatrix;
      assert.deepEqual([matrix[0], matrix[5], matrix[10]], [6, 9, 3]);
      const maximumError = prepared[groupIndex]!.prepared.levels.at(-1)!.objectSpaceErrorBound;
      assert.ok(maximumError > 0);
      const worldError = maximumError * Math.hypot(6, 9, 3);
      for (let axis = 0; axis < 3; axis++) {
        let minimum = Infinity, maximum = -Infinity;
        for (let i = axis; i < source.positions.length; i += 3) {
          const world = matrix[axis * 4 + axis]! * source.positions[i]! + matrix[12 + axis]!;
          minimum = Math.min(minimum, world); maximum = Math.max(maximum, world);
        }
        assert.ok(bounds.min[axis]! <= minimum - worldError);
        assert.ok(bounds.max[axis]! >= maximum + worldError);
      }
      for (const level of prepared[groupIndex]!.prepared.levels) {
        for (let i = 0; i < level.positions.length; i += 3) {
          for (let axis = 0; axis < 3; axis++) {
            const world = matrix[axis]! * level.positions[i]! + matrix[4 + axis]! * level.positions[i + 1]! +
              matrix[8 + axis]! * level.positions[i + 2]! + matrix[12 + axis]!;
            assert.ok(world >= bounds.min[axis]! && world <= bounds.max[axis]!);
          }
        }
      }
    }
  }
  env.finishDispose();
  await result.dispose();
  const unsupported = fixture(quantizedGridGlb(true), true);
  const fallback = await createTerraStaticRendererGpuLodScene(device, unsupported.input, unsupported.factories);
  assert.equal(fallback.state, 'fallback');
  if (fallback.state === 'fallback') assert.match(fallback.reason, /NORMAL.*unit length/);
});

test('mixed GLB retains large source geometry while reducing an eligible primitive', async () => {
  const source = parseGLB(buildMixedSmallPrimitiveGlb());
  const json = structuredClone(source.json) as Record<string, any>;
  const count = 65_537 * 3;
  const binary = new Uint8Array(source.bin!.length + count * 4);
  binary.set(source.bin!);
  const firstIndexView = json.bufferViews[json.accessors[4].bufferView];
  const firstIndices = new DataView(source.bin!.buffer, source.bin!.byteOffset + firstIndexView.byteOffset, 12);
  const output = new DataView(binary.buffer);
  for (let index = 0; index < count; index++) {
    output.setUint32(source.bin!.length + index * 4, firstIndices.getUint32((index % 3) * 4, true), true);
  }
  json.bufferViews.push({ buffer: 0, byteOffset: source.bin!.length, byteLength: count * 4, target: 34963 });
  json.accessors.push({ bufferView: json.bufferViews.length - 1, componentType: 5125, count, type: 'SCALAR' });
  json.meshes[0].primitives[1].indices = json.accessors.length - 1;
  json.buffers[0].byteLength = binary.length;
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const padded = Math.ceil(encoded.length / 4) * 4;
  const glb = new Uint8Array(28 + padded + binary.length);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, glb.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + padded); glb.set(encoded, 20);
  view.setUint32(20 + padded, binary.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  glb.set(binary, 28 + padded);
  const env = fixture(glb);
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, env.factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  const groups = result.adapter.buildInput.groups;
  assert.ok(groups[0]!.levels.length > 1, 'eligible geometry has actual reduced levels');
  assert.ok(groups[0]!.levels[1]!.triangleCount < groups[0]!.levels[0]!.triangleCount);
  assert.equal(groups[1]!.levels.length, 1);
  assert.equal(groups[1]!.levels[0]!.triangleCount, 65_537);
  assert.equal(groups[1]!.levels[0]!.geometryIdentity, env.draws[1]!.primitive);
  assert.equal(result.validateCurrent(env.draws), undefined);
  env.finishDispose();
  await result.dispose();
});

test('mixed GLB keeps flat-shaded source draws while reducing smooth geometry', async () => {
  const source = parseGLB(buildMultiMaterialPrimitiveGlb());
  const json = structuredClone(source.json) as Record<string, any>;
  delete json.meshes[0].primitives[1].attributes.NORMAL;
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const padded = Math.ceil(encoded.length / 4) * 4;
  const glb = new Uint8Array(28 + padded + source.bin!.length);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, glb.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + padded); glb.set(encoded, 20);
  view.setUint32(20 + padded, source.bin!.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  glb.set(source.bin!, 28 + padded);
  const env = fixture(glb);
  const flat = env.draws[1]!.primitive;
  assert.equal(flat.normals, null);
  const expanded = createInterleavedGeometry(flat);
  for (let corner = 0; corner < flat.indices.length; corner++) {
    const sourceOffset = flat.indices[corner]! * 3;
    const outputOffset = expanded.indices[corner]! * 16;
    assert.deepEqual(Array.from(expanded.vertices.slice(outputOffset, outputOffset + 3)),
      Array.from(flat.positions.slice(sourceOffset, sourceOffset + 3)));
  }
  let preparations = 0;
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    createWorker() {
      const worker = env.factories.createWorker();
      return { ...worker, prepare(input, options, signal) { preparations++; return worker.prepare(input, options, signal); } };
    },
  };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  const groups = result.adapter.buildInput.groups;
  assert.equal(preparations, 1);
  assert.ok(groups[0]!.levels.length > 1);
  assert.ok(groups[0]!.levels[1]!.triangleCount < groups[0]!.levels[0]!.triangleCount);
  assert.equal(groups[1]!.levels.length, 1);
  assert.equal(groups[1]!.levels[0]!.geometryIdentity, flat);
  assert.equal(groups[1]!.levels[0]!.indexBuffer, env.draws[1]!.indexBuffer);
  env.finishDispose();
  await result.dispose();
});

test('normal-mapped primitive without tangent stays source-only while other geometry reduces', async () => {
  const source = parseGLB(buildMultiMaterialPrimitiveGlb());
  const json = structuredClone(source.json) as Record<string, any>;
  json.images = [{ uri: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4////fwAJ+wP9KobjigAAAABJRU5ErkJggg==' }];
  json.textures = [{ source: 0 }];
  json.materials[1].normalTexture = { index: 0 };
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const padded = Math.ceil(encoded.length / 4) * 4;
  const glb = new Uint8Array(28 + padded + source.bin!.length);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, glb.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + padded); glb.set(encoded, 20);
  view.setUint32(20 + padded, source.bin!.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  glb.set(source.bin!, 28 + padded);
  const env = fixture(glb);
  assert.equal(env.input.materials.materials[1]!.textures.normal?.index, 0);
  assert.equal(env.draws[1]!.primitive.attributes.TANGENT, undefined);
  let preparations = 0;
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    createWorker() {
      const worker = env.factories.createWorker();
      return { ...worker, prepare(input, options, signal) { preparations++; return worker.prepare(input, options, signal); } };
    },
  };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  const groups = result.adapter.buildInput.groups;
  assert.equal(preparations, 1);
  assert.ok(groups[0]!.levels[1]!.triangleCount < groups[0]!.levels[0]!.triangleCount);
  assert.equal(groups[1]!.levels.length, 1);
  assert.equal(groups[1]!.levels[0]!.geometryIdentity, env.draws[1]!.primitive);
  assert.equal(groups[1]!.materialBindingIdentity, env.draws[1]!.materialIdentity);
  assert.equal(groups[1]!.levels[0]!.vertexBuffer, env.draws[1]!.vertexBuffer);
  assert.equal(groups[1]!.levels[0]!.indexBuffer, env.draws[1]!.indexBuffer);
  env.finishDispose();
  await result.dispose();
});

test('GLB with unused UV1 reduces while UV1 materials without stream metadata fail closed', async () => {
  const source = parseGLB(buildMultiMaterialPrimitiveGlb());
  const json = structuredClone(source.json) as Record<string, any>;
  for (const primitive of json.meshes[0].primitives) primitive.attributes.TEXCOORD_1 = primitive.attributes.TEXCOORD_0;
  json.images = [{ uri: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4////fwAJ+wP9KobjigAAAABJRU5ErkJggg==' }];
  json.textures = [{ source: 0 }];
  json.materials[0].pbrMetallicRoughness.baseColorTexture = { index: 0, texCoord: 0 };
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const padded = Math.ceil(encoded.length / 4) * 4;
  const glb = new Uint8Array(28 + padded + source.bin!.length);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, glb.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + padded); glb.set(encoded, 20);
  view.setUint32(20 + padded, source.bin!.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  glb.set(source.bin!, 28 + padded);
  const env = fixture(glb);
  assert.ok(env.draws[0]!.primitive.attributes.TEXCOORD_1);
  assert.equal(env.input.materials.materials[0]!.textures.baseColor?.texCoord, 0);
  let preparations = 0;
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    createWorker() {
      const worker = env.factories.createWorker();
      return { ...worker, prepare(input, options, signal) {
        preparations++;
        assert.ok(input.attributes.TEXCOORD_0);
        assert.deepEqual(input.attributes.TEXCOORD_0,
          Float32Array.from(env.draws[0]!.primitive.attributes.TEXCOORD_0!.values));
        assert.equal(input.attributes.TEXCOORD_1, undefined);
        return worker.prepare(input, options, signal);
      } };
    },
  };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.equal(preparations, 2);
  for (let i = 0; i < 2; i++) {
    const group = result.adapter.buildInput.groups[i]!;
    assert.ok(group.levels[1]!.triangleCount < group.levels[0]!.triangleCount);
    assert.equal(group.levels[0]!.vertexBuffer, env.draws[i]!.vertexBuffer);
    assert.equal(group.materialBindingIdentity, env.draws[i]!.materialIdentity);
  }
  env.finishDispose();
  await result.dispose();
  const firstMaterial = env.input.materials.materials[0]!;
  const invalidMaterials = { ...env.input.materials, materials: [
    { ...firstMaterial, textures: { ...firstMaterial.textures,
      baseColor: { index: 0, texCoord: 1, colorSpace: 'srgb' as const } } },
    ...env.input.materials.materials.slice(1),
  ] };
  const rejected = await createTerraStaticRendererGpuLodScene(device, { ...env.input, materials: invalidMaterials }, env.factories);
  assert.equal(rejected.state, 'fallback');
  if (rejected.state === 'fallback') assert.match(rejected.reason, /LOD UV1 material metadata mismatch/);
});

test('non-manifold GLB primitive remains source-only and worker reduces its neighbor', async () => {
  const source = parseGLB(buildMultiMaterialPrimitiveGlb());
  const json = structuredClone(source.json) as Record<string, any>;
  const binary = new Uint8Array(source.bin!.length + 24);
  binary.set(source.bin!);
  const sourceOffset = json.bufferViews[json.accessors[4].bufferView].byteOffset;
  const indices = new DataView(binary.buffer);
  for (let index = 0; index < 6; index++) {
    indices.setUint32(source.bin!.length + index * 4, indices.getUint32(sourceOffset + (index % 3) * 4, true), true);
  }
  json.bufferViews.push({ buffer: 0, byteOffset: source.bin!.length, byteLength: 24, target: 34963 });
  json.accessors.push({ bufferView: json.bufferViews.length - 1, componentType: 5125, count: 6, type: 'SCALAR' });
  json.meshes[0].primitives[0].indices = json.accessors.length - 1;
  json.buffers[0].byteLength = binary.length;
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const padded = Math.ceil(encoded.length / 4) * 4;
  const glb = new Uint8Array(28 + padded + binary.length);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, glb.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + padded); glb.set(encoded, 20);
  view.setUint32(20 + padded, binary.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  glb.set(binary, 28 + padded);
  const env = fixture(glb);
  let requests = 0;
  const workerFactory = (): ViewerAttributeAwareLodWorkerLike => ({
    onmessage: null, onerror: null, onmessageerror: null,
    postMessage(message) {
      const request = message as any;
      requests++;
      const input = { positions: new Float32Array(request.positions), indices: new Uint32Array(request.indices),
        attributes: Object.fromEntries(Object.entries(request.attributes).map(([name, bytes]) => [name, new Float32Array(bytes as ArrayBuffer)])) };
      try {
        const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: request.targetTriangleCounts });
        const repacked = repackAttributeAwareLodSetForViewer(prepared);
        queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type: 'result', id: request.id, prepared, repacked }) }));
      } catch (error) {
        const code = error instanceof AttributeAwareLodUnsupportedTopologyError ? 'unsupported-topology' : undefined;
        queueMicrotask(() => this.onmessage?.({ data: { type: 'error', id: request.id, code, message: String(error) } }));
      }
    },
    terminate() {},
  });
  const factories: TerraStaticGpuLodFactories = { ...env.factories,
    createWorker: () => new ViewerAttributeAwareLodWorkerClient({ workerFactory }) };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.equal(requests, 2);
  const groups = result.adapter.buildInput.groups;
  assert.equal(groups[0]!.levels.length, 1);
  assert.equal(groups[0]!.levels[0]!.geometryIdentity, env.draws[0]!.primitive);
  assert.ok(groups[1]!.levels[1]!.triangleCount < groups[1]!.levels[0]!.triangleCount);
  env.finishDispose();
  await result.dispose();
});

test('mixed GLB keeps inconsistent-winding primitive source-only while reducing its neighbor', async () => {
  const source = parseGLB(buildMultiMaterialPrimitiveGlb()), json = structuredClone(source.json) as Record<string, any>;
  const sourceAccessor = json.accessors[json.meshes[0].primitives[0].indices];
  const sourceView = json.bufferViews[sourceAccessor.bufferView];
  const size = sourceAccessor.count * 4, originalOffset = (sourceView.byteOffset ?? 0) + (sourceAccessor.byteOffset ?? 0);
  const binary = new Uint8Array(source.bin!.length + size);
  binary.set(source.bin!); binary.set(source.bin!.subarray(originalOffset, originalOffset + size), source.bin!.length);
  const indices = new DataView(binary.buffer), first = indices.getUint32(source.bin!.length, true);
  indices.setUint32(source.bin!.length, indices.getUint32(source.bin!.length + 4, true), true);
  indices.setUint32(source.bin!.length + 4, first, true);
  json.bufferViews.push({ buffer: 0, byteOffset: source.bin!.length, byteLength: size, target: 34963 });
  json.accessors.push({ bufferView: json.bufferViews.length - 1, componentType: 5125, count: sourceAccessor.count, type: 'SCALAR' });
  json.meshes[0].primitives[0].indices = json.accessors.length - 1; json.buffers[0].byteLength = binary.length;
  const encoded = new TextEncoder().encode(JSON.stringify(json)), padded = Math.ceil(encoded.length / 4) * 4;
  const glb = new Uint8Array(28 + padded + binary.length), view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, glb.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true); glb.fill(0x20, 20, 20 + padded); glb.set(encoded, 20);
  view.setUint32(20 + padded, binary.length, true); view.setUint32(24 + padded, 0x004e4942, true); glb.set(binary, 28 + padded);
  const env = fixture(glb), codes: string[] = [], messages: string[] = [];
  const workerFactory = (): ViewerAttributeAwareLodWorkerLike => ({
    onmessage: null, onerror: null, onmessageerror: null,
    postMessage(message) {
      const request = message as any;
      const input = { positions: new Float32Array(request.positions), indices: new Uint32Array(request.indices),
        attributes: Object.fromEntries(Object.entries(request.attributes).map(([name, bytes]) => [name, new Float32Array(bytes as ArrayBuffer)])) };
      try {
        const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: request.targetTriangleCounts });
        const repacked = repackAttributeAwareLodSetForViewer(prepared);
        queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type: 'result', id: request.id, prepared, repacked }) }));
      } catch (error) {
        const code = error instanceof AttributeAwareLodUnsupportedTopologyError ? 'unsupported-topology' : undefined;
        if (code) { codes.push(code); messages.push(String(error)); }
        queueMicrotask(() => this.onmessage?.({ data: { type: 'error', id: request.id, code, message: String(error) } }));
      }
    },
    terminate() {},
  });
  const factories: TerraStaticGpuLodFactories = { ...env.factories, createWorker: () => new ViewerAttributeAwareLodWorkerClient({ workerFactory }) };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.deepEqual(codes, ['unsupported-topology']);
  assert.match(messages[0]!, /adjacent faces must have consistent winding/);
  const groups = result.adapter.buildInput.groups;
  assert.equal(groups[0]!.levels.length, 1);
  assert.equal(groups[0]!.levels[0]!.geometryIdentity, env.draws[0]!.primitive);
  assert.equal(groups[0]!.levels[0]!.indexBuffer, env.draws[0]!.indexBuffer);
  assert.equal(groups[0]!.materialBindingIdentity, env.draws[0]!.materialIdentity);
  assert.equal(groups[1]!.materialBindingIdentity, env.draws[1]!.materialIdentity);
  assert.ok(groups[1]!.levels.length > 1 && groups[1]!.levels[1]!.triangleCount < groups[1]!.levels[0]!.triangleCount);
  env.finishDispose(); await result.dispose();
});

test('mixed GLB keeps ambiguous coincident and bow-tie primitives while reducing neighbors', async () => {
  for (const kind of ['coincident', 'bow-tie'] as const) {
    const source = parseGLB(buildMultiMaterialPrimitiveGlb()), json = structuredClone(source.json) as Record<string, any>;
    const coordinates = kind === 'coincident'
      ? [0,0,0, 1,0,0, 0,1,0, 0,0,0, -1,0,0, 0,-1,0]
      : [0,0,0, 1,0,0, 0,1,0, -1,0,0, 0,-1,0];
    const positions = new Float32Array(coordinates), count = positions.length / 3;
    const normals = new Float32Array(Array.from({ length: count }, () => [0,0,1]).flat());
    const indices = new Uint32Array(kind === 'coincident' ? [0,1,2,3,4,5] : [0,1,2,0,3,4]);
    const offset = source.bin!.length, binary = new Uint8Array(offset + positions.byteLength + normals.byteLength + indices.byteLength);
    binary.set(source.bin!); binary.set(new Uint8Array(positions.buffer), offset);
    binary.set(new Uint8Array(normals.buffer), offset + positions.byteLength);
    binary.set(new Uint8Array(indices.buffer), offset + positions.byteLength + normals.byteLength);
    const viewStart = json.bufferViews.length, accessorStart = json.accessors.length;
    json.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: positions.byteLength },
      { buffer: 0, byteOffset: offset + positions.byteLength, byteLength: normals.byteLength },
      { buffer: 0, byteOffset: offset + positions.byteLength + normals.byteLength, byteLength: indices.byteLength });
    json.accessors.push({ bufferView: viewStart, componentType: 5126, count, type: 'VEC3', min: [-1,-1,0], max: [1,1,0] },
      { bufferView: viewStart + 1, componentType: 5126, count, type: 'VEC3' },
      { bufferView: viewStart + 2, componentType: 5125, count: 6, type: 'SCALAR' });
    json.meshes[0].primitives[0].attributes = { POSITION: accessorStart, NORMAL: accessorStart + 1 };
    json.meshes[0].primitives[0].indices = accessorStart + 2; json.buffers[0].byteLength = binary.length;
    const encoded = new TextEncoder().encode(JSON.stringify(json)), padded = Math.ceil(encoded.length / 4) * 4;
    const glb = new Uint8Array(28 + padded + binary.length), view = new DataView(glb.buffer);
    view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, glb.length, true);
    view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true); glb.fill(0x20, 20, 20 + padded); glb.set(encoded, 20);
    view.setUint32(20 + padded, binary.length, true); view.setUint32(24 + padded, 0x004e4942, true); glb.set(binary, 28 + padded);
    const env = fixture(glb), errors: string[] = [];
    const factories: TerraStaticGpuLodFactories = { ...env.factories, createWorker() {
      const worker = env.factories.createWorker();
      return { ...worker, async prepare(input, options, signal) {
        try { return await worker.prepare(input, options, signal); }
        catch (error) {
          if (error instanceof AttributeAwareLodUnsupportedTopologyError) {
            errors.push(error.message); throw new ViewerAttributeAwareLodWorkerUnsupportedTopologyError(error.message);
          }
          throw error;
        }
      } };
    } };
    const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
    assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
    if (result.state !== 'ready') continue;
    assert.match(errors[0]!, kind === 'coincident' ? /coincident referenced vertices/ : /boundary vertex must have one connected path fan/);
    const groups = result.adapter.buildInput.groups;
    assert.equal(groups[0]!.levels.length, 1);
    assert.equal(groups[0]!.levels[0]!.geometryIdentity, env.draws[0]!.primitive);
    assert.equal(groups[0]!.levels[0]!.indexBuffer, env.draws[0]!.indexBuffer);
    assert.equal(groups[0]!.materialBindingIdentity, env.draws[0]!.materialIdentity);
    assert.ok(groups[1]!.levels.length > 1 && groups[1]!.levels[1]!.triangleCount < groups[1]!.levels[0]!.triangleCount);
    env.finishDispose(); await result.dispose();
  }
});

test('unclassified worker failures do not become source-only success', async () => {
  const env = fixture(buildMultiMaterialPrimitiveGlb());
  let calls = 0;
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    createWorker: () => ({
      async prepare() { calls++; throw new Error('worker out of memory'); },
      dispose() {},
    }),
  };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(result.state, 'fallback');
  assert.equal(calls, 1);
  if (result.state === 'fallback') {
    assert.match(result.reason, /worker out of memory/);
    assert.equal(result.workBudgetSourceOnlyPrimitiveCount, null);
  }
});

test('mixed multi-material instanced GLB keeps small source-only primitive while reducing other geometry', async () => {
  const env = fixture(buildMixedSmallPrimitiveGlb());
  assert.equal(env.input.parsed.primitives.length, 2);
  assert.equal(env.draws.length, 4);
  assert.notEqual(env.draws[0]!.node.worldMatrix[14], env.draws[2]!.node.worldMatrix[14]);
  assert.equal(env.draws[1]!.primitive.indices.length, 3);
  let preparations = 0;
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    createWorker() {
      const worker = env.factories.createWorker();
      return { ...worker, prepare(input, options, signal) {
        preparations += 1;
        return worker.prepare(input, options, signal);
      } };
    },
  };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(preparations, 1, 'only the reducible primitive enters the worker');
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.equal(result.adapter.buildInput.groups.length, 2);
  for (let groupIndex = 0; groupIndex < result.drawsByGroup.length; groupIndex += 1) {
    const draws = result.drawsByGroup[groupIndex]!;
    const group = result.adapter.buildInput.groups[groupIndex]!;
    assert.equal(draws.length, 2);
    assert.equal(draws[0]!.primitive, draws[1]!.primitive);
    assert.equal(draws[0]!.materialIdentity, draws[1]!.materialIdentity);
    assert.equal(draws[0]!.vertexBuffer, draws[1]!.vertexBuffer);
    assert.equal(group.materialBindingIdentity, draws[0]!.materialIdentity);
    assert.equal(group.levels.length === 1, draws[0]!.primitive.indices.length === 3);
  }
  assert.notEqual(result.drawsByGroup[0]![0]!.materialIdentity, result.drawsByGroup[1]![0]!.materialIdentity);
  assert.equal(result.validateCurrent(env.draws), undefined);
  const changed = env.draws[2]!.node.localMatrix;
  changed[12] += 1;
  env.draws[2]!.node.setLocalMatrix(changed);
  assert.equal(result.validateCurrent(env.draws), 'instance-transform-changed');
  env.finishDispose();
  await result.dispose();
});

test('one-triangle-only GLB falls back without starting worker or allocating cache', async () => {
  const source = parseGLB(buildMixedSmallPrimitiveGlb());
  const json = structuredClone(source.json) as Record<string, any>;
  json.meshes[0].primitives[0].indices = json.meshes[0].primitives[1].indices;
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const padded = Math.ceil(encoded.length / 4) * 4;
  const glb = new Uint8Array(28 + padded + source.bin!.length);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, glb.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + padded); glb.set(encoded, 20);
  view.setUint32(20 + padded, source.bin!.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  glb.set(source.bin!, 28 + padded);
  const env = fixture(glb);
  let created = 0;
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    createWorker() { created++; return env.factories.createWorker(); },
    createCache(device, budget) { created++; return env.factories.createCache(device, budget); },
  };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.deepEqual(result, { state: 'fallback', reason: 'scene has no reduced LODs', workBudgetSourceOnlyPrimitiveCount: 0 });
  assert.equal(created, 0);
});

test('transform changes invalidate LOD bounds and a rebuilt mixed scene keeps original material and buffer identities', async () => {
  const env = fixture(buildMixedSmallPrimitiveGlb());
  const original = await createTerraStaticRendererGpuLodScene(device, env.input, env.factories);
  assert.equal(original.state, 'ready', original.state === 'fallback' ? original.reason : '');
  if (original.state !== 'ready') return;
  const node = env.draws[0]!.node;
  const changed = node.localMatrix;
  changed[12] = 7;
  changed[13] = -2;
  node.setLocalMatrix(changed);
  assert.equal(original.validateCurrent(env.draws), 'instance-transform-changed');
  env.finishDispose();
  await original.dispose();

  const replacement = await createTerraStaticRendererGpuLodScene(device, {
    ...env.input, sceneGeneration: env.input.sceneGeneration + 1,
  }, env.factories);
  assert.equal(replacement.state, 'ready', replacement.state === 'fallback' ? replacement.reason : '');
  if (replacement.state !== 'ready') return;
  assert.equal(replacement.validateCurrent(env.draws), undefined);
  assert.equal(replacement.owner.sceneGeneration, 2);
  for (const group of replacement.adapter.buildInput.groups) {
    assert.deepEqual([group.instances[0]!.worldMatrix[12], group.instances[0]!.worldMatrix[13]], [7, -2]);
    const matching = env.draws.find(draw => draw.primitive === group.primitiveIdentity)!;
    assert.equal(group.materialBindingIdentity, matching.materialIdentity);
    assert.equal(group.levels[0]!.vertexBuffer, matching.vertexBuffer);
    assert.equal(group.levels[0]!.indexBuffer, matching.indexBuffer);
  }
  await replacement.dispose();
});

test('effective instance override rebuilds bounds and invalidates stale snapshots', async () => {
  const env = fixture(buildMixedSmallPrimitiveGlb());
  const override = new Float32Array(env.draws[0]!.node.worldMatrix);
  override[0] = -2;
  override[12] = 37;
  override[13] = -8;
  const draws = env.draws.map((draw, index) => index < 2
    ? { ...draw, effectiveWorldMatrix: override } : draw);
  const result = await createTerraStaticRendererGpuLodScene(device, { ...env.input, draws }, env.factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.equal(result.validateCurrent(draws), undefined);
  for (const group of result.adapter.buildInput.groups) {
    const instance = group.instances[0]!;
    assert.equal(instance.worldMatrix[0], -2);
    assert.equal(instance.worldMatrix[12], 37);
    const bounds = result.adapter.buildInput.clusters[instance.clusterIndex!]!.bounds;
    const primitive = env.draws.find(draw => draw.primitive === group.primitiveIdentity)!.primitive;
    for (const index of primitive.indices) {
      const x = -2 * primitive.positions[index * 3]! + 37;
      assert.ok(bounds.min[0]! <= x && bounds.max[0]! >= x);
    }
    assert.notEqual(group.instances[1]!.worldMatrix[12], 37);
  }
  override[12] = 90;
  assert.equal(result.validateCurrent(draws), 'instance-transform-changed');
  env.finishDispose();
  await result.dispose();
});

test('worker clone and trusted provenance support mixed reduced and source-only GLB primitives', async () => {
  const env = fixture(buildMixedSmallPrimitiveGlb());
  let terminated = false;
  const workerFactory = (): ViewerAttributeAwareLodWorkerLike => ({
    onmessage: null, onerror: null, onmessageerror: null,
    postMessage(message) {
      const request = message as {
        id: number; positions: ArrayBuffer; indices: ArrayBuffer; attributes: Record<string, ArrayBuffer>;
        targetTriangleCounts: number[];
      };
      const source = {
        positions: new Float32Array(request.positions), indices: new Uint32Array(request.indices),
        attributes: Object.fromEntries(Object.entries(request.attributes).map(([name, bytes]) => [name, new Float32Array(bytes)])),
      };
      const prepared = prepareAttributeAwareLods(source, { targetTriangleCounts: request.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      const reply = structuredClone({ type: 'result', id: request.id, prepared, repacked });
      queueMicrotask(() => this.onmessage?.({ data: reply }));
    },
    terminate() { terminated = true; },
  });
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    createWorker: () => new ViewerAttributeAwareLodWorkerClient({ workerFactory }),
  };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.deepEqual(result.adapter.buildInput.groups.map(group => group.levels.length > 1), [true, false]);
  env.finishDispose();
  await result.dispose();
  assert.equal(terminated, true);
});

test('unreduced worker result stays source-only while another primitive reduces', async () => {
  const env = fixture(buildMultiMaterialPrimitiveGlb());
  let request = 0;
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    createWorker: () => {
      const worker = env.factories.createWorker();
      return {
        ...worker,
        prepare(input, options, signal) {
          request += 1;
          return worker.prepare(input, request === 2 ? { targetTriangleCounts: [] } : options, signal);
        },
      };
    },
  };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.deepEqual(result.adapter.buildInput.groups.map(group => group.levels.length > 1), [true, false]);
  env.finishDispose();
  await result.dispose();
});

test('scene with no reduced levels retains ordinary direct fallback', async () => {
  const env = fixture(buildMultiMaterialPrimitiveGlb());
  let ownerCreations = 0;
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    createWorker: () => {
      const worker = env.factories.createWorker();
      return {
        ...worker,
        prepare(input, _options, signal) {
          return worker.prepare(input, { targetTriangleCounts: [] }, signal);
        },
      };
    },
    async createOwner(...args) {
      ownerCreations += 1;
      return env.factories.createOwner(...args);
    },
  };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.deepEqual(result, { state: 'fallback', reason: 'scene has no reduced LODs', workBudgetSourceOnlyPrimitiveCount: 0 });
  assert.equal(ownerCreations, 0);
  assert.deepEqual(env.released, ['result', 'result', 'worker', 'cache']);
});

test('scene candidate maps shared primitive instances and retires owner before cache leases', async () => {
  const env = fixture();
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, env.factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.equal(result.drawsByGroup.flat().length, env.draws.length);
  const sourceBytes = env.draws[0]!.vertexBuffer.size + env.draws[0]!.indexBuffer.size;
  const readbackBytes = result.adapter.buildInput.groups.reduce((total, group) =>
    total + group.instances.length * group.levels.length * 20, 0);
  assert.equal(result.adapter.buildInput.maxTotalBytes, sourceBytes + env.input.maxGpuBytes - readbackBytes);
  assert.equal(result.validateCurrent(env.draws), undefined);
  assert.equal(result.validateCurrent([...env.draws].reverse()), 'source draw changed');
  const disposal = result.dispose();
  assert.deepEqual(env.released, ['owner-start']);
  env.finishDispose();
  await disposal;
  assert.deepEqual(env.released, ['owner-start', 'owner-end', 'lease', 'result', 'worker', 'cache']);
  await result.dispose();
  assert.equal(env.released.filter(value => value === 'owner-start').length, 1);
});

test('compact model storage follows group order, reserves budget and retires after owner', async (t) => {
  const usage = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true, value: { STORAGE: 1, COPY_DST: 2 } });
  t.after(() => { if (usage) Object.defineProperty(globalThis, 'GPUBufferUsage', usage); else Reflect.deleteProperty(globalThis, 'GPUBufferUsage'); });
  const env = fixture();
  const allocations: Array<{ size: number; data: Float32Array; destroyed: boolean }> = [];
  const compactDevice = {
    limits: { maxBufferSize: 1 << 24, maxStorageBufferBindingSize: 1 << 24 },
    pushErrorScope() {}, async popErrorScope() { return null; },
    createBuffer({ size }: GPUBufferDescriptor) {
      const allocation = { size: Number(size), data: new Float32Array(Number(size) / 4), destroyed: false };
      allocations.push(allocation);
      return Object.assign(allocation, { destroy() { allocation.destroyed = true; } });
    },
    queue: { writeBuffer(buffer: typeof allocations[number], _offset: number, data: ArrayBuffer) {
      buffer.data.set(new Float32Array(data));
    }, async onSubmittedWorkDone() {} },
  } as unknown as GPUDevice;
  const cpuWorkspace = env.draws.length * 416 + 144;
  let factoryCalls = 0;
  const rejected = await createTerraStaticRendererGpuLodScene(compactDevice, {
    ...env.input, maxGpuLodCpuSnapshotBytes: cpuWorkspace - 1,
    compactModelLayout: {} as GPUBindGroupLayout,
    compactModelRecord: () => { throw new Error('must not pack'); },
  }, { ...env.factories, createWorker() { factoryCalls++; return env.factories.createWorker(); } });
  assert.equal(rejected.state, 'fallback');
  if (rejected.state === 'fallback') assert.match(rejected.reason, /CPU workspace budget/);
  assert.equal(factoryCalls, 0);
  assert.equal(allocations.length, 0);
  const ready = await createTerraStaticRendererGpuLodScene(compactDevice, {
    ...env.input, maxGpuLodCpuSnapshotBytes: cpuWorkspace,
    compactModelLayout: {} as GPUBindGroupLayout,
    compactModelRecord: draw => {
      const values = new Float32Array(36);
      values.set(draw.effectiveWorldMatrix ?? draw.node.worldMatrix);
      values[32] = 1; values[33] = env.draws.findIndex(item => item.identity === draw.identity);
      return values;
    },
  }, { ...env.factories, async createOwner(...args) {
    const candidate = await env.factories.createOwner(...args);
    return { ...candidate, compactBuckets: [] };
  } });
  assert.equal(ready.state, 'ready', ready.state === 'fallback' ? ready.reason : '');
  if (ready.state !== 'ready') return;
  const readback = ready.adapter.buildInput.groups.reduce((total, group) =>
    total + group.instances.length * group.levels.length * 40, 0);
  const sourceBytes = env.draws[0]!.vertexBuffer.size + env.draws[0]!.indexBuffer.size;
  assert.equal(ready.adapter.buildInput.maxTotalBytes, sourceBytes + env.input.maxGpuBytes - readback - env.draws.length * 144);
  assert.equal(ready.compactModelBuffers!.length, ready.drawsByGroup.length);
  assert.equal(ready.compactModelSnapshot!.workspaceBytes, cpuWorkspace);
  ready.drawsByGroup.forEach((group, groupIndex) => group.forEach((draw, index) => {
    assert.equal(allocations[groupIndex]!.data[index * 36 + 33], env.draws.findIndex(item => item.identity === draw.identity));
    const matrix = ready.compactModelSnapshot!.copyWorldMatrices().flatMap(value => Array.from(value));
    const globalIndex = ready.drawsByGroup.slice(0, groupIndex).reduce((sum, items) => sum + items.length, 0) + index;
    assert.deepEqual(Array.from(allocations[groupIndex]!.data.slice(index * 36, index * 36 + 16)), matrix.slice(globalIndex * 16, globalIndex * 16 + 16));
  }));
  const disposal = ready.dispose();
  assert.equal(allocations.some(item => item.destroyed), false);
  env.finishDispose();
  await disposal;
  assert.equal(allocations.every(item => item.destroyed), true);

  const changed = fixture(); changed.finishDispose();
  const allocationCount = allocations.length;
  const stale = await createTerraStaticRendererGpuLodScene(compactDevice, {
    ...changed.input, compactModelLayout: {} as GPUBindGroupLayout,
    compactModelRecord: draw => { const record = new Float32Array(36); record.set(draw.node.worldMatrix); record[32] = 1; return record; },
  }, { ...changed.factories, async createOwner(...args) {
    const owner = await changed.factories.createOwner(...args);
    const node = changed.draws[0]!.node;
    const local = node.localMatrix; local[12] += 1; node.setLocalMatrix(local);
    return { ...owner, compactBuckets: [] };
  } });
  assert.equal(stale.state, 'fallback');
  if (stale.state === 'fallback') assert.match(stale.reason, /snapshot differs from owner transforms/);
  assert.equal(allocations.length, allocationCount, 'stale owner mismatch allocates no compact model buffer');
  assert.ok(changed.released.includes('owner-end'), 'stale owner is retired');
});

test('inconsistent shared source buffers fail before worker or cache creation', async () => {
  for (const field of ['vertexBuffer', 'indexBuffer'] as const) {
    const env = fixture(buildMixedSmallPrimitiveGlb());
    const draws = [...env.draws];
    const original = draws[3]!;
    draws[3] = { ...original, [field]: { size: original[field].size, usage: original[field].usage } as GPUBuffer };
    let factoryCalls = 0;
    const factories: TerraStaticGpuLodFactories = {
      ...env.factories,
      createWorker() { factoryCalls++; return env.factories.createWorker(); },
      createCache(device, budget) { factoryCalls++; return env.factories.createCache(device, budget); },
    };
    const result = await createTerraStaticRendererGpuLodScene(device, { ...env.input, draws }, factories);
    assert.deepEqual(result, { state: 'fallback', reason: 'shared primitive has inconsistent source buffers', workBudgetSourceOnlyPrimitiveCount: null });
    assert.equal(factoryCalls, 0);
    assert.deepEqual(env.released, []);
  }
});

test('incomplete draw sets and allocation failure retain direct fallback and release partial setup', async () => {
  const env = fixture();
  const incomplete = await createTerraStaticRendererGpuLodScene(device,
    { ...env.input, draws: env.draws.slice(1) }, env.factories);
  assert.equal(incomplete.state, 'fallback');
  const tooSmall = await createTerraStaticRendererGpuLodScene(device, { ...env.input, maxGpuBytes: 1 }, env.factories);
  assert.equal(tooSmall.state, 'fallback');
  assert.deepEqual(env.released, ['lease', 'result', 'worker', 'cache']);
  env.released.length = 0;
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    createCache() { throw new Error('injected cache failure'); },
  };
  const failure = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(failure.state, 'fallback');
  assert.deepEqual(env.released, ['worker']);
});

test('owner disposal failure still releases cache and worker resources', async () => {
  const env = fixture();
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    async createOwner(device, input, factories) {
      const candidate = await env.factories.createOwner(device, input, factories);
      return { ...candidate, async dispose() { await candidate.dispose(); throw new Error('injected disposal failure'); } };
    },
  };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  const disposal = result.dispose();
  env.finishDispose();
  await assert.rejects(disposal, /injected disposal failure/);
  assert.deepEqual(env.released, ['owner-start', 'owner-end', 'lease', 'result', 'worker', 'cache']);
});

test('stale scene after asynchronous owner creation is disposed before releasing borrowed geometry', async () => {
  const env = fixture();
  let signalDispose!: () => void;
  const disposalStarted = new Promise<void>(resolve => { signalDispose = resolve; });
  const factories: TerraStaticGpuLodFactories = {
    ...env.factories,
    async createOwner(device, input, factories) {
      const candidate = await env.factories.createOwner(device, input, factories);
      env.setCurrent(false);
      return { ...candidate, async dispose() { const done = candidate.dispose(); signalDispose(); await done; } };
    },
  };
  const building = createTerraStaticRendererGpuLodScene(device, env.input, factories);
  await disposalStarted;
  assert.deepEqual(env.released, ['owner-start']);
  env.finishDispose();
  const result = await building;
  assert.equal(result.state, 'fallback');
  assert.deepEqual(env.released, ['owner-start', 'owner-end', 'lease', 'result', 'worker', 'cache']);
});


test('work-exhausted primitive remains source-only while other GLB geometry is reduced', async () => {
  const env = fixture(buildMultiMaterialPrimitiveGlb());
  let count = 0;
  const factories: TerraStaticGpuLodFactories = { ...env.factories, createWorker() {
    const worker = env.factories.createWorker();
    return { ...worker, prepare(input, options, signal) {
      count++;
      if (count === 1) return Promise.reject(new ViewerAttributeAwareLodWorkerWorkBudgetExceededError('work limit'));
      return worker.prepare(input, options, signal);
    } };
  } };
  const result = await createTerraStaticRendererGpuLodScene(device, env.input, factories);
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.equal(count, 2);
  assert.equal(result.workBudgetSourceOnlyPrimitiveCount, 1);
  assert.equal(result.adapter.buildInput.groups[0]!.levels.length, 1);
  assert.ok(result.adapter.buildInput.groups[1]!.levels.length > 1);
  env.finishDispose(); await result.dispose();
});
