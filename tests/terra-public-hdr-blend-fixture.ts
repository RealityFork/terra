export interface HdrBlendFixtureOptions { reverse?: boolean; nearAlpha?: number; occluder?: boolean }

/** Independent straight-alpha compositor; SDR clamps each linear layer before blending. */
export function hdrBlendExpected(options:HdrBlendFixtureOptions={},hdr=true):number[] {
  const srgb=(v:number)=>v<=.0031308?12.92*v:1.055*v**(1/2.4)-.055;
  const encode=(v:number)=>srgb(Math.max(0,Math.min(1,v)));
  const tone=(v:number)=>srgb(v/(1+v));
  if(options.occluder)return [.1,.2,.3].map(value=>Math.round(255*(hdr?tone(value):encode(value))));
  const opaque=[.2,.4,.6],a=[4,2,1],b=[0,4,0];
  const layers=options.reverse?[[a,options.nearAlpha??.5],[b,.25]]:[[b,.25],[a,options.nearAlpha??.5]];
  let color=opaque;
  for(const [value,alpha] of layers as Array<[number[],number]>) {
    const source=hdr?value:value.map(v=>Math.max(0,Math.min(1,v)));
    color=color.map((v,i)=>v*(1-alpha)+source[i]!*alpha);
  }
  return color.map(value=>Math.round(255*(hdr?tone(value):encode(value))));
}

/** Three non-intersecting parallel planes; node order intentionally differs from depth order. */
export function hdrBlendFixture(options:HdrBlendFixtureOptions={}):Uint8Array {
  const positions=new Float32Array([-1,-1,0, 1,-1,0, 1,1,0, -1,1,0]);
  const normals=new Float32Array([0,0,1, 0,0,1, 0,0,1, 0,0,1]);
  const indices=new Uint16Array([0,1,2,0,2,3]);
  const binary=new Uint8Array(positions.byteLength+normals.byteLength+indices.byteLength);
  binary.set(new Uint8Array(positions.buffer));binary.set(new Uint8Array(normals.buffer),positions.byteLength);
  binary.set(new Uint8Array(indices.buffer),positions.byteLength+normals.byteLength);
  const material=(emissive: number[],alpha:number,blend:boolean,strength?:number)=>({
    alphaMode:blend?'BLEND':'OPAQUE',
    pbrMetallicRoughness:{baseColorFactor:[0,0,0,alpha],metallicFactor:1,roughnessFactor:1},
    emissiveFactor:emissive,...(strength?{extensions:{KHR_materials_emissive_strength:{emissiveStrength:strength}}}:{})
  });
  const doc={
    asset:{version:'2.0'},extensionsUsed:['KHR_materials_emissive_strength'],extensionsRequired:['KHR_materials_emissive_strength'],
    buffers:[{byteLength:binary.length}],bufferViews:[
      {buffer:0,byteOffset:0,byteLength:positions.byteLength},
      {buffer:0,byteOffset:positions.byteLength,byteLength:normals.byteLength},
      {buffer:0,byteOffset:positions.byteLength+normals.byteLength,byteLength:indices.byteLength},
    ], accessors:[
      {bufferView:0,componentType:5126,count:4,type:'VEC3',min:[-1,-1,0],max:[1,1,0]},
      {bufferView:1,componentType:5126,count:4,type:'VEC3'},
      {bufferView:2,componentType:5123,count:6,type:'SCALAR'},
    ],
    materials:[material([.2,.4,.6],1,false),material([1,.5,.25],options.nearAlpha??.5,true,4),
      material([0,1,0],.25,true,4),material([.1,.2,.3],1,false)],
    meshes:[0,1,2,3].map(material=>({primitives:[{attributes:{POSITION:0,NORMAL:1},indices:2,material}]})),
    nodes:[{mesh:1,translation:[0,0,options.reverse ? .2 : .4]},{mesh:2,translation:[0,0,options.reverse ? .4 : .2]},
      {mesh:0,translation:[0,0,0]},...(options.occluder?[{mesh:3,translation:[0,0,.6]}]:[])],
    scenes:[{nodes:options.occluder?[0,1,2,3]:[0,1,2]}],scene:0,
  };
  const json=new TextEncoder().encode(JSON.stringify(doc)),padded=Math.ceil(json.length/4)*4,binPadded=Math.ceil(binary.length/4)*4;
  const out=new Uint8Array(28+padded+binPadded),view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,binPadded,true);view.setUint32(24+padded,0x004e4942,true);out.set(binary,28+padded);
  return out;
}
