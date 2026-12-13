import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import { clusterTriangleMesh } from '../../geometry/mesh-clusters.ts';
import { extractFrustumPlanes } from '../../geometry/frustum.ts';

export interface StaticShadowClusterOptions {
  readonly maxBytes: number;
  /** Optional index-only simplifier. Returned indices must address the input vertices, and error is in world units. */
  readonly simplify?: (primitive: StaticPrimitive, worldPositions: Float32Array) =>
    { readonly indices: Uint32Array; readonly error: number } | null;
}
export interface StaticShadowClusterSample {
  readonly gpuMs: number | null;
  readonly submittedTriangles: number;
  readonly reducedClusters: number;
}
export interface StaticShadowClusterDraw {
  readonly primitive: StaticPrimitive;
  readonly instance: { readonly node: { readonly worldMatrix: Float32Array } };
  readonly blend: boolean;
  readonly indexCount: number;
}
const strideWords = 8;
const argsStride = strideWords * 4;
const maxClusterTriangles = 64;

const shader = /* wgsl */ `
struct Frame { planes: array<vec4f,6>, viewDepth: vec4f, control: vec4f }
struct Cluster { sphere: vec4f, range: vec4u }
struct Draw { sphere: vec4f, values: vec4f, range: vec4u }
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage,read> clusters: array<Cluster>;
@group(0) @binding(2) var<storage,read> draws: array<Draw>;
@group(0) @binding(3) var<storage,read> indices: array<u32>;
@group(0) @binding(4) var<storage,read_write> visible: array<u32>;
@group(0) @binding(5) var<storage,read_write> args: array<atomic<u32>>;
var<workgroup> destination: u32;
@compute @workgroup_size(64) fn compact(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let cluster = clusters[group.x];
  let draw = draws[cluster.range.z];
  let base = cluster.range.z * 8u;
  if (lane == 0u) {
    destination = 0xffffffffu;
    let closestDepth = dot(frame.viewDepth, vec4f(draw.sphere.xyz,1)) - draw.sphere.w;
    let reduced = frame.control.y > 0.0 && draw.values.x >= 0.0 && closestDepth > 0.1
      && draw.values.x * frame.control.x <= frame.control.y * closestDepth;
    if (reduced == (cluster.range.w != 0u)) {
      var included = true;
      for (var p = 0u; p < 6u; p++) {
        let plane = frame.planes[p];
        let magnitude = dot(abs(plane.xyz),abs(cluster.sphere.xyz))+abs(plane.w)+cluster.sphere.w+1.0;
        included = included && dot(plane,vec4f(cluster.sphere.xyz,1)) >= -cluster.sphere.w - 0.000004*magnitude;
      }
      if (included) {
        let offset = atomicAdd(&args[base],cluster.range.y);
        if (offset + cluster.range.y <= draw.range.y) {
          destination = draw.range.x + offset;
          if (reduced) { atomicAdd(&args[base+5u],1u); }
        }
      }
    }
  }
  workgroupBarrier();
  let start = workgroupUniformLoad(&destination);
  if (start == 0xffffffffu) { return; }
  for (var i = lane; i < cluster.range.y; i += 64u) {
    visible[start+i] = indices[cluster.range.x+i];
  }
}

@compute @workgroup_size(64) fn finish(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&draws)) { return; }
  let draw = draws[id.x];
  let base = id.x*8u;
  if (atomicLoad(&args[base]) > draw.range.y) { atomicStore(&args[base],0u); }
  atomicStore(&args[base+1u],1u);
  atomicStore(&args[base+2u],draw.range.x);
}
`;

function toWorld(primitive: StaticPrimitive, m: Float32Array) {
  const result = new Float32Array(primitive.positions.length);
  for (let i=0;i<result.length;i+=3) {
    const [x,y,z]=[primitive.positions[i]!,primitive.positions[i+1]!,primitive.positions[i+2]!];
    for (let axis=0;axis<3;axis++) result[i+axis]=m[axis]!*x+m[axis+4]!*y+m[axis+8]!*z+m[axis+12]!;
  }
  return result;
}

export async function createStaticShadowClusters<T extends StaticShadowClusterDraw>(
  device: GPUDevice, input: readonly T[], options: StaticShadowClusterOptions, timing: boolean,
) {
  if (!Number.isSafeInteger(options.maxBytes) || options.maxBytes < 4096) throw new RangeError('Invalid cluster budget');
  const slots = new Map<T, number>();
  const indexStreams: Uint32Array[] = [];
  const clusterRecords: number[] = [], drawRecords: number[] = [];
  let packedCount=0, outputCount=0;
  let untouched=0, sourceCount=0;
  let lodDraws=0;
  const admit = () => {
    const bytes = (packedCount+outputCount)*4 + clusterRecords.length*4 + drawRecords.length*4 + (slots.size*2+1)*argsStride + 512;
    if (bytes > options.maxBytes) throw new RangeError('Clustered shadow geometry exceeds its GPU buffer budget');
  };
  for (const draw of input) {
    const primitive=draw.primitive;
    sourceCount+=draw.indexCount/3;
    if (!primitive.normals || draw.blend || draw.indexCount !== primitive.indices.length || primitive.indices.length===0) {
      untouched+=draw.indexCount/3;
      continue;
    }
    const positions=toWorld(primitive,draw.instance.node.worldMatrix);
    const source=clusterTriangleMesh(positions,primitive.indices,{maxTriangles:maxClusterTriangles});
    const drawId=slots.size;
    slots.set(draw,drawId);
    const low=[Infinity,Infinity,Infinity], high=[-Infinity,-Infinity,-Infinity];
    for (const cluster of source.clusters) {
      for(let axis=0;axis<3;axis++){
        low[axis]=Math.min(low[axis]!,cluster.bounds.min[axis]!);
        high[axis]=Math.max(high[axis]!,cluster.bounds.max[axis]!);
      }
    }
    const center=low.map((x,i)=>(x+high[i]!)*.5);
    const radius=Math.hypot(...high.map((x,i)=>x-center[i]!));
    const simplified=options.simplify?.(primitive,positions);
    const hasLod=!!simplified && simplified.indices.length>=3 && simplified.indices.length<primitive.indices.length
      && Number.isFinite(simplified.error) && simplified.error>=0;
    function add(level: typeof source, lod: number) {
      for(const c of level.clusters) {
        clusterRecords.push(...c.bounds.center,c.bounds.radius,packedCount+c.firstIndex,c.indexCount,drawId,lod);
      }
      indexStreams.push(level.indices);
      packedCount+=level.indices.length;
      admit();
    }
    drawRecords.push(...center,radius,hasLod ? Math.max(.001,simplified.error) : -1,0,0,0,outputCount,primitive.indices.length,0,0);
    outputCount+=primitive.indices.length;
    add(source,0);
    if (hasLod) {
      add(clusterTriangleMesh(positions,simplified.indices,{maxTriangles:maxClusterTriangles}),1);
      lodDraws++;
    }
  }
  if (!slots.size) throw new Error('Scene has no eligible static clustered draws');
  const clusterCount=clusterRecords.length/8;
  if (clusterCount>device.limits.maxComputeWorkgroupsPerDimension || Math.ceil(slots.size/64)>device.limits.maxComputeWorkgroupsPerDimension)
    throw new RangeError('Too many clusters or draws for one WebGPU dispatch');
  function pack(records: number[], stride: number, floatWords: number) {
    const buffer = new ArrayBuffer(records.length*4);
    const f=new Float32Array(buffer), u=new Uint32Array(buffer);
    for (let i=0;i<records.length;i++) {
      if (i%stride<floatWords) f[i]=records[i]!;
      else u[i]=records[i]!;
    }
    return buffer;
  }
  const owned: GPUBuffer[]=[];
  let query: GPUQuerySet | undefined;
  let scopes=0;
  let busy=false, closed=false, readTask: Promise<void> | undefined;
  const canTime=timing && device.features.has('timestamp-query');
  const release=()=>{query?.destroy();for(const buffer of owned)buffer.destroy();};
  function buffer(label:string,size:number,usage:GPUBufferUsageFlags,data?:ArrayBuffer) {
    if (size>device.limits.maxBufferSize || ((usage&GPUBufferUsage.STORAGE)!==0 && size>device.limits.maxStorageBufferBindingSize))
      throw new RangeError('Cluster GPU buffer exceeds device limits: '+label);
    const handle=device.createBuffer({label,size,usage,mappedAtCreation:data!==undefined});
    owned.push(handle);
    if (data) { new Uint8Array(handle.getMappedRange()).set(new Uint8Array(data));handle.unmap(); }
    return handle;
  }
  try {
    device.pushErrorScope('out-of-memory');scopes++;
    device.pushErrorScope('validation');scopes++;
    const module = device.createShaderModule({code:shader,label:'Terra static cluster selector'});
    const entries: GPUBindGroupLayoutEntry[] = [
      {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}},
      ...[1,2,3,4,5].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:binding<4?'read-only-storage' as const:'storage' as const}})),
    ];
    const layout=device.createBindGroupLayout({entries});
    const pl=device.createPipelineLayout({bindGroupLayouts:[layout]});
    const [compact,finish]=await Promise.all(['compact','finish'].map(entryPoint=>device.createComputePipelineAsync({layout:pl,compute:{module,entryPoint}})));
    const frames=buffer('Terra cluster camera',128,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    const records=buffer('Terra world clusters',clusterRecords.length*4,GPUBufferUsage.STORAGE,pack(clusterRecords,8,4));
    const draws=buffer('Terra cluster draws',drawRecords.length*4,GPUBufferUsage.STORAGE,pack(drawRecords,12,8));
    const packed=new Uint32Array(packedCount);let cursor=0;
    for (const s of indexStreams) { packed.set(s,cursor);cursor+=s.length; }
    const source=buffer('Terra clustered source indices',packed.byteLength,GPUBufferUsage.STORAGE,packed.buffer);
    const visible=buffer('Terra compacted indices',outputCount*4,GPUBufferUsage.STORAGE|GPUBufferUsage.INDEX);
    const args=buffer('Terra indirect args',slots.size*argsStride,GPUBufferUsage.STORAGE|GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC);
    const sampleBytes=16+slots.size*argsStride;
    const readback=buffer('Terra cluster diagnostics',sampleBytes,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
    let resolve:GPUBuffer|undefined;
    if(canTime) {
      query=device.createQuerySet({type:'timestamp',count:2});
      resolve=buffer('Terra cluster timestamp resolve',16,GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC);
    }
    const group=device.createBindGroup({layout,entries:[frames,records,draws,source,visible,args].map((handle,binding)=>({binding,resource:{buffer:handle}}))});
    let error:GPUError|null=null;
    while(scopes>0){scopes--;error=(await device.popErrorScope()) ?? error;}
    if(error)throw new Error(error.message);
    return {
      lodDraws,
      encode(encoder: GPUCommandEncoder, matrix:Float32Array, pixels:number, errorPixels:number) {
        const {planes}=extractFrustumPlanes(matrix);
        const f=new Float32Array(32);
        planes.forEach((p,i)=>f.set([...p.normal,p.distance],i*4));
        f.set([matrix[3]!,matrix[7]!,matrix[11]!,matrix[15]!],24);
        f.set([pixels,errorPixels,0,0],28);
        device.queue.writeBuffer(frames,0,f);
        encoder.clearBuffer(args);
        const a=encoder.beginComputePass({label:'Terra cull and compact mesh clusters'});
        a.setPipeline(compact!);a.setBindGroup(0,group);a.dispatchWorkgroups(clusterCount);a.end();
        const b=encoder.beginComputePass({label:'Terra emit cluster draw commands'});
        b.setPipeline(finish!);b.setBindGroup(0,group);b.dispatchWorkgroups(Math.ceil(slots.size/64));b.end();
      },
      draw(pass: GPURenderPassEncoder, draw:T): boolean {
        const i=slots.get(draw);
        if (i===undefined) return false;
        pass.setIndexBuffer(visible,'uint32');
        pass.drawIndexedIndirect(args,i*argsStride);
        return true;
      },
      startSample(encoder: GPUCommandEncoder) {
        if (busy || closed) return false;
        if (query) encoder.beginComputePass({timestampWrites:{querySet:query,beginningOfPassWriteIndex:0}}).end();
        return true;
      },
      endSample(encoder: GPUCommandEncoder, culled:boolean) {
        if (query && resolve) {
          encoder.beginComputePass({timestampWrites:{querySet:query,endOfPassWriteIndex:1}}).end();
          encoder.resolveQuerySet(query,0,2,resolve,0);
          encoder.copyBufferToBuffer(resolve,0,readback,0,16);
        }
        if (culled) encoder.copyBufferToBuffer(args,0,readback,16,slots.size*argsStride);
      },
      readSample(culled:boolean, accept:(sample:StaticShadowClusterSample)=>void) {
        busy=true;
        readTask=readback.mapAsync(GPUMapMode.READ).then(()=>{
          const mapped=readback.getMappedRange();
          const stamps=new BigUint64Array(mapped,0,2);
          const gpuMs=canTime && stamps[1]!>=stamps[0]! ? Number(stamps[1]!-stamps[0]!)/1e6 : null;
          const words=new Uint32Array(mapped,16);
          let submittedTriangles=culled?untouched:sourceCount;
          let reducedClusters=0;
          if(culled) for(let i=0;i<words.length;i+=strideWords){
            submittedTriangles+=words[i]!/3; reducedClusters+=words[i+5]!;
          }
          readback.unmap();
          if(!closed)accept({gpuMs,submittedTriangles,reducedClusters});
        }).catch(()=>{}).finally(()=>{busy=false;});
      },
      async dispose() {
        if(closed)return;
        closed=true;
        await readTask;
        release();
      },
    };
  } catch(error) {
    while(scopes>0){scopes--;await device.popErrorScope().catch(()=>{});}
    release();throw error;
  }
}
