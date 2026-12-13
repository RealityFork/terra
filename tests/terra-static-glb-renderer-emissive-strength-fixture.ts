import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH } from '../src/terra/gltf/materials/gltf-emissive-strength.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

export interface TerraStaticRendererEmissiveFixtureOptions {
  readonly strength?: number;
  readonly emissiveFactor?: readonly [number, number, number];
  readonly baseColor?: readonly [number, number, number, number];
  readonly metallic?: number;
  readonly roughness?: number;
  readonly required?: boolean;
}

function align4(length:number):number{return (length+3)&~3;}
function encodeGlb(document:Record<string,unknown>,bin:Uint8Array):Uint8Array{
  const json=new TextEncoder().encode(JSON.stringify(document)),jl=align4(json.byteLength),bl=align4(bin.byteLength),total=12+8+jl+8+bl;
  const out=new Uint8Array(total),view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,total,true);
  view.setUint32(12,jl,true);view.setUint32(16,0x4e4f534a,true);out.fill(0x20,20,20+jl);out.set(json,20);
  const offset=20+jl;view.setUint32(offset,bl,true);view.setUint32(offset+4,0x004e4942,true);out.set(bin,offset+8);return out;
}

/** Self-contained static renderer GLB with an optional required emissiveStrength extension. */
export function buildTerraStaticRendererEmissiveFixture(
  options:TerraStaticRendererEmissiveFixtureOptions={},
):Uint8Array{
  const parsed=parseGLB(buildStaticRendererGlb());
  if(!parsed.bin)throw new Error('static renderer fixture must include a BIN chunk');
  const document=structuredClone(parsed.json) as Record<string,unknown>;
  const materials=document.materials as Array<Record<string,unknown>>;
  const material=materials[0]!;
  const pbr=material.pbrMetallicRoughness as Record<string,unknown>;
  pbr.baseColorFactor=options.baseColor??[0,0,0,1];
  pbr.metallicFactor=options.metallic??1;
  pbr.roughnessFactor=options.roughness??1;
  material.emissiveFactor=options.emissiveFactor??[0.03,0.08,0.12];
  if(options.strength!==undefined){
    material.extensions={[KHR_MATERIALS_EMISSIVE_STRENGTH]:{emissiveStrength:options.strength}};
    const used=new Set(document.extensionsUsed as string[]??[]);
    used.add(KHR_MATERIALS_EMISSIVE_STRENGTH);document.extensionsUsed=[...used];
    if(options.required){
      const required=new Set(document.extensionsRequired as string[]??[]);
      required.add(KHR_MATERIALS_EMISSIVE_STRENGTH);document.extensionsRequired=[...required];
    }
  }
  return encodeGlb(document,parsed.bin);
}
