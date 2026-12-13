import { parseGLB } from '../src/terra/gltf/glb.ts';
import { aoUv1Fixture } from './terra-public-ao-uv1-fixture.ts';

export type AoOnlyVariant = 'core' | 'override' | 'reference' | 'off' | 'missing' | 'malformed' | 'requires-uv0';
/** One OPAQUE AO-only primitive; real UV1 is identical to the FLOAT UV0 reference. */
export function aoUv1OnlyFixture(variant: AoOnlyVariant): Uint8Array {
  const source=parseGLB(aoUv1Fixture(variant==='reference'?'reference':'uv1'));
  if(!source.bin)throw new Error('Missing BIN');
  const doc=structuredClone(source.json) as Record<string,any>;
  const attrs=doc.meshes[0].primitives[0].attributes, ao=doc.materials[0].occlusionTexture;
  if(variant!=='reference')delete attrs.TEXCOORD_0;
  if(variant==='core'){ao.texCoord=1;delete ao.extensions.KHR_texture_transform.texCoord;}
  if(variant==='off')ao.strength=0;
  if(variant==='missing')delete attrs.TEXCOORD_1;
  if(variant==='malformed')doc.accessors[attrs.TEXCOORD_1].type='SCALAR';
  if(variant==='requires-uv0')doc.materials[0].pbrMetallicRoughness.baseColorTexture={index:0,texCoord:0};
  const bin=new Uint8Array(source.bin),json=new TextEncoder().encode(JSON.stringify(doc)),padded=Math.ceil(json.length/4)*4;
  const out=new Uint8Array(28+padded+bin.length),view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,bin.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);
  return out;
}
