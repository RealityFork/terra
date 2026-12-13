#!/usr/bin/env node
// Read-only inventory, not a glTF validator or a prediction of renderer success.
import { openSync, readSync, closeSync, statSync, realpathSync } from 'node:fs';
import { resolve, dirname, relative, isAbsolute, sep, extname } from 'node:path';

const HEADER_LIMIT = 1024 * 1024;
const JSON_LIMIT = 64 * 1024 * 1024;
function readRange(path, offset, length) {
  const fd = openSync(path, 'r');
  try {
    const result = Buffer.alloc(length);
    const read = readSync(fd, result, 0, length, offset);
    return result.subarray(0, read);
  } finally { closeSync(fd); }
}
function imageSize(b) {
  if (b.length >= 24 && b.subarray(0, 8).equals(Buffer.from([137,80,78,71,13,10,26,10])) &&
      b.toString('ascii', 12, 16) === 'IHDR') return { format:'png', width:b.readUInt32BE(16), height:b.readUInt32BE(20) };
  if (b.length < 4 || b[0] !== 0xff || b[1] !== 0xd8) return null;
  let p = 2;
  while (p + 4 <= b.length) {
    if (b[p++] !== 0xff) return null;
    while (p < b.length && b[p] === 0xff) p++;
    const marker = b[p++];
    if (marker === 0xd9 || marker === 0xda) return null;
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
    if (p + 2 > b.length) return null;
    const size = b.readUInt16BE(p);
    if (size < 2 || p + size > b.length) return null;
    if ([0xc0,0xc1,0xc2,0xc3,0xc5,0xc6,0xc7,0xc9,0xca,0xcb,0xcd,0xce,0xcf].includes(marker) && size >= 7) {
      return { format:'jpeg', height:b.readUInt16BE(p + 3), width:b.readUInt16BE(p + 5) };
    }
    p += size;
  }
  return null;
}
function rgbaEstimate(width, height) {
  let w=width, h=height, pixels=0;
  while (true) {
    pixels += w*h;
    if (w === 1 && h === 1) break;
    w=Math.max(1,Math.floor(w/2)); h=Math.max(1,Math.floor(h/2));
  }
  return { baseBytes:width*height*4, fullMipChainBytes:pixels*4 };
}
function increment(map, key, n=1) { map[key] = (map[key] ?? 0) + n; }
function within(root, path) {
  const rel = relative(root, path);
  return rel !== '..' && !rel.startsWith('..' + sep) && !isAbsolute(rel);
}
function parseData(uri) {
  const comma=uri.indexOf(',');
  if (comma < 0 || !/;base64$/i.test(uri.slice(0,comma))) return { error:'unsupported non-base64 data URI' };
  const value=uri.slice(comma+1);
  if (!/^[A-Za-z0-9+/]*={0,2}$/.test(value) || value.length%4!==0) return { error:'malformed base64 data URI' };
  const padding=value.endsWith('==')?2:value.endsWith('=')?1:0;
  const length=value.length/4*3-padding;
  return { length, read:() => Buffer.from(value.slice(0,Math.min(value.length,Math.ceil(HEADER_LIMIT/3)*4)), 'base64').subarray(0,HEADER_LIMIT) };
}
function parseDocument(path) {
  const size=statSync(path).size;
  if (extname(path).toLowerCase() === '.glb') {
    const head=readRange(path,0,20);
    if (head.length!==20 || head.readUInt32LE(0)!==0x46546c67 || head.readUInt32LE(4)!==2 ||
        head.readUInt32LE(8)!==size || head.readUInt32LE(16)!==0x4e4f534a) throw Error('invalid GLB header');
    const jsonSize=head.readUInt32LE(12);
    if (jsonSize>JSON_LIMIT || 20+jsonSize>size) throw Error('GLB JSON exceeds limit or file size');
    const doc=JSON.parse(readRange(path,20,jsonSize).toString('utf8').replace(/[\u0000 ]+$/g,''));
    const chunkOffset=20+jsonSize, chunk=readRange(path,chunkOffset,8);
    let bin;
    if (chunk.length===8 && chunk.readUInt32LE(4)===0x004e4942) {
      const length=chunk.readUInt32LE(0);
      if (chunkOffset+8+length>size) throw Error('invalid GLB binary length');
      bin={ path, offset:chunkOffset+8, length };
    }
    return {doc,size,bin};
  }
  if (extname(path).toLowerCase()!=='.gltf') throw Error('expected a .gltf or .glb file');
  if (size>JSON_LIMIT) throw Error('glTF JSON exceeds 64 MiB inventory limit');
  return {doc:JSON.parse(readRange(path,0,size).toString('utf8')),size,bin:undefined};
}
function inspect(input) {
  const path=realpathSync(resolve(input)), root=realpathSync(dirname(path));
  const {doc,size,bin}=parseDocument(path);
  const resources=new Map(), warnings=[];
  function local(uri) {
    if (typeof uri!=='string') return { error:'missing URI' };
    if (uri.startsWith('data:')) return parseData(uri);
    if (/^[a-z][a-z0-9+.-]*:/i.test(uri) || uri.startsWith('//') || /[?#]/.test(uri) || /%2f|%5c/i.test(uri)) return {error:'non-local or unsupported URI'};
    let decoded;
    try { decoded=decodeURIComponent(uri); } catch { return {error:'invalid URI encoding'}; }
    if (decoded.includes('\\') || decoded.includes('\0')) return {error:'unsupported URI path'};
    try {
      const file=realpathSync(resolve(root,decoded));
      if (!within(root,file)) return {error:'resource escapes asset directory'};
      const st=statSync(file);
      if (!st.isFile()) return {error:'resource is not a file'};
      resources.set(file,{path:relative(root,file),bytes:st.size});
      return {length:st.size, read:()=>readRange(file,0,Math.min(st.size,HEADER_LIMIT)),
        readAt:(offset,length)=>readRange(file,offset,length)};
    } catch (error) { return {error:'resource unavailable: '+(error instanceof Error ? error.message : String(error))}; }
  }
  const buffers=(doc.buffers ?? []).map((buffer,i) => {
    const source=buffer.uri===undefined && i===0 && bin ? {length:bin.length, glb:bin} : local(buffer.uri);
    if (source.error) warnings.push('buffer '+i+': '+source.error);
    return {source, declaredBytes:buffer.byteLength};
  });
  const images=(doc.images ?? []).map((image,i) => {
    let source;
    if (image.uri!==undefined) source=local(image.uri);
    else {
      const view=doc.bufferViews?.[image.bufferView], backing=view && buffers[view.buffer]?.source;
      if (!view || !backing || backing.error) source={error:'image bufferView unavailable'};
      else {
        const start=view.byteOffset ?? 0, len=view.byteLength;
        if (!Number.isSafeInteger(start) || !Number.isSafeInteger(len) || start<0 || len<0 || start+len>backing.length) source={error:'image bufferView out of range'};
        else if (backing.glb) source={length:len,read:()=>readRange(backing.glb.path,backing.glb.offset+start,Math.min(len,HEADER_LIMIT))};
        else if (backing.readAt) source={length:len,read:()=>backing.readAt(start,Math.min(len,HEADER_LIMIT))};
        else if (backing.read && start < HEADER_LIMIT) source={length:len,read:()=>backing.read().subarray(start,start+Math.min(len,HEADER_LIMIT))};
        else source={error:'image bufferView has no readable backing'};
      }
    }
    if (source.error) return {index:i,uri:image.uri ?? null,mimeType:image.mimeType ?? null,error:source.error};
    let dimensions=null;
    try { dimensions=imageSize(source.read()); } catch (error) { warnings.push('image '+i+': '+String(error)); }
    return {index:i,uri:image.uri ?? null,mimeType:image.mimeType ?? null,compressedBytes:source.length,
      dimensions, rgba8Estimate:dimensions && dimensions.width>0 && dimensions.height>0 ? rgbaEstimate(dimensions.width,dimensions.height) : null};
  });
  const modes={}, attributes={}, alphaModes={}, requiredExtensions=doc.extensionsRequired ?? [], usedExtensions=doc.extensionsUsed ?? [];
  const materialExtensions={};
  for (const material of doc.materials ?? []) {
    increment(alphaModes,material.alphaMode ?? 'OPAQUE');
    for (const extension of Object.keys(material.extensions ?? {})) increment(materialExtensions,extension);
  }
  const primitives=[];
  for (const [meshIndex,mesh] of (doc.meshes ?? []).entries()) {
    for (const [primitiveIndex,primitive] of (mesh.primitives ?? []).entries()) {
      const mode=primitive.mode ?? 4;
      increment(modes,String(mode));
      for (const key of Object.keys(primitive.attributes ?? {})) increment(attributes,key);
      const vertices=doc.accessors?.[primitive.attributes?.POSITION]?.count ?? null;
      const indices=primitive.indices===undefined ? vertices : doc.accessors?.[primitive.indices]?.count ?? null;
      const triangles=typeof indices==='number' ? mode===4 ? Math.floor(indices/3) : [5,6].includes(mode) ? Math.max(0,indices-2) : null : null;
      primitives.push({meshIndex,primitiveIndex,vertices,indices,triangles,mode,material:primitive.material ?? null,
        attributes:Object.keys(primitive.attributes ?? {}),extensions:Object.keys(primitive.extensions ?? {}),
        exceedsLodPrimitiveLimit:typeof vertices==='number' && typeof triangles==='number' ? vertices>16384 || triangles>32768 : null});
    }
  }
  let selectedScene=null;
  const sceneIndex=doc.scene ?? ((doc.scenes?.length ?? 0)>0 ? 0 : undefined), scene=doc.scenes?.[sceneIndex];
  if (scene) {
    const counts=new Map(), visiting=new Set();
    function walk(index) {
      if (visiting.has(index)) { warnings.push('cycle at node '+index);return; }
      const node=doc.nodes?.[index];
      if (!node) { warnings.push('missing node '+index);return; }
      visiting.add(index);
      if (Number.isInteger(node.mesh)) counts.set(node.mesh,(counts.get(node.mesh)??0)+1);
      for (const child of node.children ?? []) walk(child);
      visiting.delete(index);
    }
    for (const root of scene.nodes ?? []) walk(root);
    let primitiveInstances=0, triangleInstances=0, unknownTriangles=0;
    for (const primitive of primitives) {
      const n=counts.get(primitive.meshIndex) ?? 0;
      primitiveInstances += n;
      if (primitive.triangles===null) unknownTriangles += n;
      else triangleInstances += n*primitive.triangles;
    }
    selectedScene={index:sceneIndex,meshInstances:[...counts].map(([meshIndex,count])=>({meshIndex,count})),
      primitiveInstances,triangleInstances,unknownTriangleInstances:unknownTriangles};
  } else warnings.push('selected scene unavailable; instance totals not computed');
  const external=[...resources.values()].sort((a,b)=>a.path.localeCompare(b.path));
  return {
    scope:'Read-only metadata inventory, not validation, GPU allocation, import, or a compatibility guarantee. RGBA8 estimates exclude sharing, GPU alignment and format differences.',
    input:{path,bytes:size,asset:doc.asset ?? null,format:extname(path).toLowerCase()},
    extensions:{used:usedExtensions,required:requiredExtensions,materialCounts:materialExtensions},
    counts:{scenes:doc.scenes?.length ?? 0,nodes:doc.nodes?.length ?? 0,meshes:doc.meshes?.length ?? 0,
      primitives:primitives.length,materials:doc.materials?.length ?? 0,images:images.length,textures:doc.textures?.length ?? 0,
      buffers:buffers.length,skins:doc.skins?.length ?? 0,animations:doc.animations?.length ?? 0},
    selectedScene, materialAlphaModes:alphaModes, primitiveModes:modes, vertexAttributes:attributes,
    primitives, images, buffers:buffers.map((b,i)=>({index:i,declaredBytes:b.declaredBytes,actualBytes:b.source.length ?? null,error:b.source.error ?? null})),
    externalResources:external, externalResourceBytes:external.reduce((sum,item)=>sum+item.bytes,0),warnings,
  };
}
try {
  if (process.argv.length !== 3) throw Error('Usage: node scripts/terra-gltf-inventory.mjs <path-to.gltf-or.glb>');
  console.log(JSON.stringify(inspect(process.argv[2]),null,2));
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode=1;
}
