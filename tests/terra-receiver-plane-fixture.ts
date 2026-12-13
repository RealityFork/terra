import { parseGLB } from '../src/terra/gltf/glb.ts';
import { shadowSidednessFixture, type ShadowSidednessVariant } from './terra-public-shadow-sidedness-fixture.ts';
import { lodShadowFixture } from './terra-public-lod-shadow-fixture.ts';

/** Reverse only caster winding: same OPAQUE geometry, transforms and shadow fit. */
export function compactReceiverPlaneFixture(back: boolean): Uint8Array {
  const bytes=lodShadowFixture();
  if(!back)return bytes;
  const doc=parseGLB(bytes).json as Record<string,any>;
  const accessor=doc.accessors[doc.meshes[0].primitives[1].indices], bufferView=doc.bufferViews[accessor.bufferView];
  if(accessor.componentType!==5125 || accessor.count%3!==0 || bufferView.byteStride!==undefined)throw new Error('unexpected caster index format');
  const jsonLength=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength).getUint32(12,true);
  const offset=28+jsonLength+(bufferView.byteOffset??0)+(accessor.byteOffset??0);
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  for(let i=0;i<accessor.count;i+=3){const a=offset+(i+1)*4,b=offset+(i+2)*4;const value=view.getUint32(a,true);view.setUint32(a,view.getUint32(b,true),true);view.setUint32(b,value,true);}
  return bytes;
}

/** Preserve the reference's zero-alpha MASK anchor and fixed opaque fit. */
export function receiverPlaneFixture(variant: ShadowSidednessVariant, casterHeight: number): Uint8Array {
  if (casterHeight !== 0.5 && casterHeight !== 0.1) throw new RangeError('unsupported fixture height');
  const parsed = parseGLB(shadowSidednessFixture(variant));
  if (!parsed.bin) throw new Error('Missing fixture binary');
  const doc = structuredClone(parsed.json) as Record<string, any>;
  doc.nodes[1].translation = [0,0,casterHeight-0.5];
  const bytes = new Uint8Array(parsed.bin);
  const json = new TextEncoder().encode(JSON.stringify(doc)), padded=Math.ceil(json.length/4)*4;
  const out=new Uint8Array(28+padded+bytes.length), view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,bytes.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(bytes,28+padded);
  return out;
}
