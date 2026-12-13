export interface ShadowSidednessVariant { mask: boolean; back: boolean; mirrored: boolean; doubleSided: boolean; noCaster?: boolean }

/** OPAQUE receiver and an offset, open caster. MASK uses a 2x1 alpha 0/255 texture. */
export function shadowSidednessFixture(variant: ShadowSidednessVariant): Uint8Array {
  const position = new Float32Array([-1.5,-1.5,0, 1.5,-1.5,0, 1.5,1.5,0, -1.5,1.5,0,
    -0.4,-0.4,0.5, 0.4,-0.4,0.5, 0.4,0.4,0.5, -0.4,0.4,0.5]);
  const normal = new Float32Array(Array.from({length: 8}, () => [0,0,1]).flat());
  const uv = new Float32Array([0,0, 1,0, 1,1, 0,1, 0,0, 1,0, 1,1, 0,1]);
  // The degenerate OPAQUE triangle fixes z=.5 in every opaque bounds without rasterizing.
  const indices = new Uint32Array([0,1,2,0,2,3,4,4,4, ...(variant.back ? [4,6,5,4,7,6] : [4,5,6,4,6,7])]);
  const png = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEElEQVR4nGP4//8/AxD/BwAe6gb6OStlagAAAABJRU5ErkJggg=='), c => c.charCodeAt(0));
  const arrays = [new Uint8Array(position.buffer),new Uint8Array(normal.buffer),new Uint8Array(uv.buffer),new Uint8Array(indices.buffer),png];
  const views: Array<Record<string, number>> = []; let size = 0;
  for (const data of arrays) { size = Math.ceil(size/4)*4; views.push({buffer:0,byteOffset:size,byteLength:data.byteLength}); size += data.byteLength; }
  const binary = new Uint8Array(Math.ceil(size/4)*4); arrays.forEach((data,i)=>binary.set(data,views[i]!.byteOffset));
  const doc = {
    asset:{version:'2.0'}, buffers:[{byteLength:binary.byteLength}], bufferViews:views,
    accessors:[
      {bufferView:0,componentType:5126,count:8,type:'VEC3',min:[-1.5,-1.5,0],max:[1.5,1.5,0.5]},
      {bufferView:1,componentType:5126,count:8,type:'VEC3'},
      {bufferView:2,componentType:5126,count:8,type:'VEC2'},
      {bufferView:3,componentType:5125,count:9,type:'SCALAR',byteOffset:0},
      {bufferView:3,componentType:5125,count:6,type:'SCALAR',byteOffset:36},
    ],
    images:[{bufferView:4,mimeType:'image/png'}],samplers:[{magFilter:9728,minFilter:9728,wrapS:33071,wrapT:33071}],
    textures:[{source:0,sampler:0}],
    materials:[
      {pbrMetallicRoughness:{baseColorFactor:[0.8,0.8,0.8,1],metallicFactor:0,roughnessFactor:1}},
      {alphaMode:variant.mask || variant.noCaster?'MASK':'OPAQUE',alphaCutoff:0.5,doubleSided:variant.doubleSided,
       pbrMetallicRoughness:{baseColorFactor:[1,1,1,variant.noCaster?0:1],metallicFactor:0,roughnessFactor:1,...(variant.mask && !variant.noCaster?{baseColorTexture:{index:0}}:{})}},
      {alphaMode:'MASK',alphaCutoff:0.5,pbrMetallicRoughness:{baseColorFactor:[1,1,1,0],metallicFactor:0,roughnessFactor:1}},
    ],
    meshes:[
      {primitives:[{attributes:{POSITION:0,NORMAL:1,TEXCOORD_0:2},indices:3,material:0}]},
      {primitives:[{attributes:{POSITION:0,NORMAL:1,TEXCOORD_0:2},indices:4,material:1}]},
      {primitives:[{attributes:{POSITION:0,NORMAL:1,TEXCOORD_0:2},indices:4,material:2}]},
    ],
    nodes:[{mesh:0},{mesh:1,...(variant.mirrored?{scale:[-1,1,1]}:{})},{mesh:2,...(variant.mirrored?{scale:[-1,1,1]}:{})}],scenes:[{nodes:[0,1,2]}],scene:0,
  };
  const json=new TextEncoder().encode(JSON.stringify(doc)), padded=Math.ceil(json.length/4)*4;
  const out=new Uint8Array(28+padded+binary.length), view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,binary.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(binary,28+padded);
  return out;
}
