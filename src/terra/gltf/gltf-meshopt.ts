import { parseGLB } from './glb.ts';

export const EXT_MESHOPT_COMPRESSION = 'EXT_meshopt_compression';

export interface TerraMeshoptDecoder {
  readonly supported: boolean;
  readonly ready: Promise<unknown>;
  decodeGltfBuffer(target: Uint8Array, count: number, stride: number, source: Uint8Array,
    mode: 'ATTRIBUTES' | 'TRIANGLES' | 'INDICES', filter: 'NONE' | 'OCTAHEDRAL' | 'QUATERNION' | 'EXPONENTIAL'): void;
}

export type TerraMeshoptDecoderSource = TerraMeshoptDecoder | (() => Promise<TerraMeshoptDecoder>);

type Document = Record<string, unknown>;
type DecodeJob = {
  readonly index: number;
  readonly start: number;
  readonly bytes: number;
  readonly count: number;
  readonly stride: number;
  readonly mode: Parameters<TerraMeshoptDecoder['decodeGltfBuffer']>[4];
  readonly filter: Parameters<TerraMeshoptDecoder['decodeGltfBuffer']>[5];
  readonly destination: number;
};
const align4=(n:number)=>Math.ceil(n/4)*4;
function object(value: unknown, label: string): Document {
  if (!value || typeof value!=='object' || Array.isArray(value)) throw new TypeError(label+' must be an object');
  return value as Document;
}
function integer(value:unknown, label:string, min=0) {
  if (typeof value!=='number' || !Number.isSafeInteger(value) || value<min) throw new RangeError('Invalid '+label);
  return value;
}
function range(start:number, length:number, capacity:number, label:string) {
  if (start>capacity || length>capacity-start) throw new RangeError(label+' exceeds its glTF buffer');
}

type MeshoptView = Omit<DecodeJob, 'index' | 'destination'> & { readonly buffer: number };

/** Validate the compressed source range and decoded layout shared by both import paths. */
export function parseMeshoptView(
  view: Document,
  extension: unknown,
  size: number,
  buffers: readonly { readonly byteLength: number }[],
  label: string,
): MeshoptView {
  const entry = object(extension, label + ' Meshopt entry');
  const buffer = integer(entry.buffer, label + ' compressed buffer');
  const source = buffers[buffer];
  if (!source) throw new RangeError(label + ' references a missing compressed buffer');
  const start = integer(entry.byteOffset ?? 0, label + ' compressed offset');
  const bytes = integer(entry.byteLength, label + ' compressed length', 1);
  range(start, bytes, source.byteLength, label + ' compressed data');
  const count = integer(entry.count, label + ' compressed element count', 1);
  const stride = integer(entry.byteStride, label + ' compressed stride', 1);
  const mode = entry.mode;
  const filter = entry.filter ?? 'NONE';
  if (mode !== 'ATTRIBUTES' && mode !== 'TRIANGLES' && mode !== 'INDICES') {
    throw new Error(label + ' has an unsupported Meshopt mode');
  }
  if (filter !== 'NONE' && filter !== 'OCTAHEDRAL' && filter !== 'QUATERNION' && filter !== 'EXPONENTIAL') {
    throw new Error(label + ' has an unsupported Meshopt filter');
  }
  if (count * stride !== size || (view.byteStride !== undefined && view.byteStride !== stride) ||
      (mode === 'ATTRIBUTES' ? stride % 4 !== 0 || stride > 256 : (stride !== 2 && stride !== 4) || filter !== 'NONE') ||
      (mode === 'TRIANGLES' && count % 3 !== 0) ||
      (filter === 'OCTAHEDRAL' && stride !== 4 && stride !== 8) ||
      (filter === 'QUATERNION' && stride !== 8)) {
    throw new Error(label + ' has an invalid Meshopt stride, count or filter combination');
  }
  return { buffer, start, bytes, count, stride, mode, filter };
}

/** Decode one validated view and identify it on decoder failure. */
export function decodeMeshoptView(
  codec: TerraMeshoptDecoder,
  target: Uint8Array,
  source: Uint8Array,
  view: Omit<MeshoptView, 'buffer'>,
  index: number,
): void {
  try {
    codec.decodeGltfBuffer(target, view.count, view.stride,
      source.subarray(view.start, view.start + view.bytes), view.mode, view.filter);
  } catch (cause) {
    throw new Error('Meshopt decoding failed in bufferView ' + index, { cause });
  }
}

export function removeMeshoptDeclarations(document: Document): void {
  for (const key of ['extensionsUsed', 'extensionsRequired']) {
    if (Array.isArray(document[key]) && document[key].includes(EXT_MESHOPT_COMPRESSION)) {
      const other = document[key].filter(item => item !== EXT_MESHOPT_COMPRESSION);
      if (other.length) document[key] = other;
      else delete document[key];
    }
  }
}

/**
 * Decode self-contained EXT_meshopt_compression GLBs into the regular GLB
 * importer. Only compressed bytes in the embedded BIN are read; optional
 * external fallback buffers need not be delivered at all. The byte cap applies
 * to both input and normalized output. The host supplies the codec.
 */
export async function decodeTerraMeshoptGlb(
  bytes: Uint8Array<ArrayBuffer>, decoder: TerraMeshoptDecoderSource, maxBytes = 64*1024*1024,
): Promise<Uint8Array<ArrayBuffer>> {
  if (!Number.isSafeInteger(maxBytes) || maxBytes<32 || maxBytes>0xffffffff)
    throw new RangeError('GLB exceeds the Meshopt byte limit');
  const {json,bin}=parseGLB(bytes);
  const srcViews=Array.isArray(json.bufferViews)?json.bufferViews:[];
  // Uncompressed input preserves object identity and never initializes WASM.
  if(!srcViews.some(v=>v && typeof v==='object' && Object.hasOwn(v.extensions??{},EXT_MESHOPT_COMPRESSION))) return bytes;
  if(bytes.byteLength>maxBytes) throw new RangeError('Compressed Meshopt GLB exceeds the byte limit');
  if(!bin || !Array.isArray(json.buffers) || !json.buffers.length) throw new Error('Meshopt GLB requires an embedded BIN buffer');
  const definitions=json.buffers.map((data,i)=>object(data,'buffers['+i+']'));
  if(definitions[0]!.uri!==undefined) throw new Error('Meshopt GLB buffer 0 must be embedded');
  const embeddedLength=integer(definitions[0]!.byteLength,'BIN byteLength',1);
  if(embeddedLength>bin.byteLength || bin.byteLength-embeddedLength>3) throw new RangeError('Invalid embedded BIN length');
  const jobs:DecodeJob[]=[];
  let binaryLength=embeddedLength;
  const views=srcViews.map((data,i)=>{
    const label='bufferViews['+i+']';
    const view=object(data,label);
    const bufferId=integer(view.buffer,label+'.buffer');
    const buffer=definitions[bufferId];
    if(!buffer)throw new RangeError(label+' references a missing buffer');
    const offset=integer(view.byteOffset??0,label+'.byteOffset');
    const size=integer(view.byteLength,label+'.byteLength',1);
    range(offset,size,integer(buffer.byteLength,'buffer byteLength',1),label);
    const extensions=view.extensions===undefined?{}:object(view.extensions,label+'.extensions');
    if(!Object.hasOwn(extensions,EXT_MESHOPT_COMPRESSION)){
      if(bufferId!==0)throw new Error(label+' requires an external buffer');
      return view;
    }
    if(Object.keys(extensions).length!==1)throw new Error(label+' has another bufferView extension');
    const entry = extensions[EXT_MESHOPT_COMPRESSION];
    if (object(entry, label + ' Meshopt entry').buffer !== 0) {
      throw new Error(label + ' compressed data must be in the embedded BIN');
    }
    const compression = parseMeshoptView(view, entry, size, [{ byteLength: embeddedLength }], label);
    const destination=align4(binaryLength);
    binaryLength=destination+size;
    if(binaryLength>maxBytes)throw new RangeError('Decoded Meshopt buffers exceed the GLB byte limit');
    jobs.push({ ...compression, index: i, destination });
    const {extensions:removed,...ordinary}=view;
    return {...ordinary,buffer:0,byteOffset:destination};
  });

  const doc={...json,bufferViews:views,buffers:[{byteLength:binaryLength}]} as Document;
  removeMeshoptDeclarations(doc);
  const header=new TextEncoder().encode(JSON.stringify(doc));
  const jsonBytes=align4(header.length),paddedBin=align4(binaryLength),binOffset=28+jsonBytes,total=binOffset+paddedBin;
  if(total>maxBytes)throw new RangeError('Decoded Meshopt GLB exceeds the GLB byte limit');
  const codec = typeof decoder==='function' ? await decoder() : decoder;
  if(!codec?.supported || typeof codec.decodeGltfBuffer!=='function') throw new Error('Meshopt decoder is unavailable');
  await codec.ready;
  const result=new Uint8Array(total);
  const writer=new DataView(result.buffer);
  writer.setUint32(0,0x46546c67,true);writer.setUint32(4,2,true);writer.setUint32(8,total,true);
  writer.setUint32(12,jsonBytes,true);writer.setUint32(16,0x4e4f534a,true);
  result.fill(0x20,20,20+jsonBytes);result.set(header,20);
  writer.setUint32(20+jsonBytes,paddedBin,true);writer.setUint32(24+jsonBytes,0x004e4942,true);
  result.set(bin.subarray(0,embeddedLength),binOffset);
  for(const job of jobs){
    const start=binOffset+job.destination;
    decodeMeshoptView(codec, result.subarray(start, start + job.count * job.stride), bin, job, job.index);
  }
  return result;
}
