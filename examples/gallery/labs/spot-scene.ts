import { parseGLB } from '@realityfork/terra/render';
import { camera, type Part, type V3 } from './common.ts';

interface Document {
  asset: { version: string };
  nodes: object[];
  scenes: { nodes: number[] }[];
  meshes: { primitives: object[] }[];
  materials: object[];
  accessors: object[];
  bufferViews: { buffer: number; byteOffset?: number; byteLength: number }[];
  buffers: { byteLength: number }[];
  extensionsUsed?: string[];
  extensions?: object;
}

interface SpotLight {
  readonly position: V3;
  readonly target: V3;
  readonly color: V3;
  readonly intensity: number;
  readonly range: number;
  readonly innerConeAngle: number;
  readonly outerConeAngle: number;
}

export function makeSpotScene(art: ArrayBuffer | null, parts: readonly Part[], model: Float32Array, light: SpotLight) {
  const source = art && parseGLB(art);
  const data: Document = source ? source.json as unknown as Document : {
    asset: { version: '2.0' }, nodes: [], scenes: [{ nodes: [] }], meshes: [], materials: [],
    accessors: [], bufferViews: [], buffers: [{ byteLength: 0 }],
  };
  const scene = data.scenes[0]!;
  const initial = source?.bin ?? new Uint8Array();
  const chunks: Uint8Array[] = [initial];
  let byteLength = initial.length;
  if (source) {
    const root = data.nodes.push({ matrix: Array.from(model), children: [...scene.nodes] }) - 1;
    scene.nodes = [root];
  }

  function append(array: Float32Array | Uint32Array, type: 'VEC3' | 'SCALAR', bounds = false) {
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    const bufferView = data.bufferViews.push({ buffer: 0, byteOffset: byteLength, byteLength: bytes.length }) - 1;
    byteLength += bytes.length;
    chunks.push(bytes);
    const limits: { min?: number[]; max?: number[] } = {};
    if (bounds) {
      limits.min = [Infinity, Infinity, Infinity];
      limits.max = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < array.length; i++) {
        const axis = i%3;
        limits.min[axis] = Math.min(limits.min[axis]!, array[i]!);
        limits.max[axis] = Math.max(limits.max[axis]!, array[i]!);
      }
    }
    return data.accessors.push({ bufferView, componentType: type === 'VEC3' ? 5126 : 5125,
      count: array.length / (type === 'VEC3' ? 3 : 1), type, ...limits }) - 1;
  }
  const geometries = new Map<Part['mesh'], { attributes: { POSITION: number; NORMAL: number }; indices: number }>();
  const materialIds = new Map<Part['material'], number>();
  for (const { mesh, material, matrix } of parts) {
    let geometry = geometries.get(mesh);
    if (!geometry) {
      geometry = { attributes: { POSITION: append(mesh.positions,'VEC3',true), NORMAL: append(mesh.normals,'VEC3') },
        indices: append(mesh.indices,'SCALAR') };
      geometries.set(mesh,geometry);
    }
    let materialIndex = materialIds.get(material);
    if (materialIndex === undefined) {
      const { pbrMetallicRoughness, emissiveFactor } = material;
      materialIndex = data.materials.push({ pbrMetallicRoughness, emissiveFactor }) - 1;
      materialIds.set(material, materialIndex);
    }
    const meshIndex=data.meshes.push({ primitives: [{ ...geometry, material: materialIndex }] })-1;
    scene.nodes.push(data.nodes.push({ mesh: meshIndex, matrix: Array.from(matrix) })-1);
  }
  const { position, target, color, intensity, range, innerConeAngle, outerConeAngle } = light;
  const v = camera(position, target, 1).view;
  const matrix = [v[0],v[4],v[8],0,v[1],v[5],v[9],0,v[2],v[6],v[10],0,...position,1];
  const extension = 'KHR_lights_punctual';
  data.extensionsUsed = [...(data.extensionsUsed??[]),extension];
  data.extensions = { ...data.extensions, [extension]: { lights: [
    { type:'spot', color, intensity, range, spot:{ innerConeAngle, outerConeAngle } },
  ] } };
  const spotNodeIndex = data.nodes.push({ matrix, extensions: { [extension]:{ light:0 } } })-1;
  scene.nodes.push(spotNodeIndex);
  data.buffers[0]!.byteLength=byteLength;
  const json = new TextEncoder().encode(JSON.stringify(data));
  const jsonLength = Math.ceil(json.length / 4) * 4;
  const packed = new Uint8Array(28 + jsonLength + byteLength);
  const header = new DataView(packed.buffer);
  [0x46546c67,2,packed.length,jsonLength,0x4e4f534a].forEach((value,i)=>header.setUint32(i*4,value,true));
  packed.fill(0x20,20,20+jsonLength);
  packed.set(json,20);
  header.setUint32(20+jsonLength,byteLength,true);
  header.setUint32(24+jsonLength,0x004e4942,true);
  let offset=28+jsonLength;
  for (const chunk of chunks) { packed.set(chunk,offset); offset+=chunk.length; }
  return { bytes:packed, spotNodeIndex };
}
