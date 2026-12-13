import type { TerraDracoDecodeRequest, TerraDracoDecoder } from './gltf-draco.ts';

interface DracoHandle { readonly ptr: number }
interface DracoMesh extends DracoHandle {
  num_points(): number;
  num_faces(): number;
}
interface DracoAttribute extends DracoHandle {
  num_components(): number;
}
interface DracoStatus extends DracoHandle {
  ok(): boolean;
  error_msg(): string;
}
interface DracoInt32Array extends DracoHandle {
  GetValue(index: number): number;
  size(): number;
}
interface DracoDecoder extends DracoHandle {
  DecodeArrayToMesh(source: Int8Array, length: number, mesh: DracoMesh): DracoStatus;
  GetAttributeByUniqueId(mesh: DracoMesh, id: number): DracoAttribute;
  GetAttributeDataArrayForAllPoints(mesh: DracoMesh, attribute: DracoAttribute, type: number,
    length: number, out: number): boolean;
  GetTrianglesUInt32Array(mesh: DracoMesh, length: number, out: number): boolean;
  GetTriangleStripsFromMesh(mesh: DracoMesh, out: DracoInt32Array): number;
}

/** The JavaScript API exposed by Google's glTF build of the Draco decoder. */
export interface TerraDracoModule {
  readonly Decoder: new () => DracoDecoder;
  readonly Mesh: new () => DracoMesh;
  readonly DracoInt32Array: new () => DracoInt32Array;
  readonly DT_INT8: number;
  readonly DT_UINT8: number;
  readonly DT_INT16: number;
  readonly DT_UINT16: number;
  readonly DT_UINT32: number;
  readonly DT_FLOAT32: number;
  readonly HEAPU8: Uint8Array;
  _malloc(bytes: number): number;
  _free(pointer: number): void;
  destroy(handle: DracoHandle): void;
}

/** Adapt an initialized standalone Google Draco glTF module to Terra's loader. */
export function createTerraDracoDecoder(module: TerraDracoModule): TerraDracoDecoder {
  const components = {
    5120: [module.DT_INT8, 1],
    5121: [module.DT_UINT8, 1],
    5122: [module.DT_INT16, 2],
    5123: [module.DT_UINT16, 2],
    5125: [module.DT_UINT32, 4],
    5126: [module.DT_FLOAT32, 4],
  } as const;

  function withMemory(bytes: number, callback: (pointer: number) => void) {
    if (bytes > 0x7fffffff) throw new RangeError('Draco extraction exceeds the codec byte limit');
    const pointer = module._malloc(bytes);
    if (!pointer) throw new Error('Draco could not allocate extraction memory');
    try {
      callback(pointer);
    } finally {
      module._free(pointer);
    }
  }

  function decodeIndices(decoder: DracoDecoder, mesh: DracoMesh, request: TerraDracoDecodeRequest) {
    const { indices, mode, pointCount } = request;
    const indexCount = indices?.count ?? pointCount;
    const indexWidth = indices ? components[indices.componentType][1] : 4;
    const target = indices && new DataView(indices.bytes.buffer, indices.bytes.byteOffset, indices.bytes.byteLength);
    const maxIndex = Math.min(pointCount - 1, 2 ** (8 * indexWidth) - 2);
    const faces = mesh.num_faces();

    function write(index: number, value: number) {
      if (value < 0 || value > maxIndex) throw new RangeError('Decoded Draco index is out of range');
      if (!target) {
        if (index !== value) throw new Error('Non-indexed Draco primitive has non-sequential connectivity');
      } else if (indexWidth === 1) {
        target.setUint8(index, value);
      } else if (indexWidth === 2) {
        target.setUint16(index * 2, value, true);
      } else {
        target.setUint32(index * 4, value, true);
      }
    }

    if (mode === 4) {
      if (faces < 1 || faces * 3 !== indexCount) throw new Error('Draco face count differs from the GLB accessor');
      withMemory(indexCount * 4, pointer => {
        if (!decoder.GetTrianglesUInt32Array(mesh, indexCount * 4, pointer)) {
          throw new Error('Draco could not extract triangle indices');
        }
        const heap = module.HEAPU8;
        const values = new DataView(heap.buffer, heap.byteOffset + pointer, indexCount * 4);
        for (let i = 0; i < indexCount; i++) write(i, values.getUint32(i * 4, true));
      });
      return;
    }

    if (faces < 1 || faces > indexCount - 2) throw new Error('Draco face count exceeds the GLB strip accessor');
    const strip = new module.DracoInt32Array();
    try {
      if (decoder.GetTriangleStripsFromMesh(mesh, strip) < 1 || strip.size() !== indexCount) {
        throw new Error('Draco strip index count differs from the GLB accessor');
      }
      for (let i = 0; i < indexCount; i++) write(i, strip.GetValue(i));
    } finally {
      module.destroy(strip);
    }
  }

  return {
    decodePrimitive(request) {
      const decoder = new module.Decoder();
      let mesh: DracoMesh | undefined;
      try {
        const geometry = new module.Mesh();
        mesh = geometry;
        const source = new Int8Array(request.source.buffer, request.source.byteOffset, request.source.byteLength);
        // Draco returns borrowed status and attribute handles.
        const status = decoder.DecodeArrayToMesh(source, source.byteLength, geometry);
        if (!status?.ok()) throw new Error(status?.error_msg() || 'Draco could not decode the mesh');
        if (geometry.num_points() !== request.pointCount) throw new Error('Draco point count differs from the GLB accessors');
        decodeIndices(decoder, geometry, request);

        for (const target of request.attributes) {
          const attribute = decoder.GetAttributeByUniqueId(geometry, target.uniqueId);
          if (!attribute?.ptr || attribute.num_components() !== target.components) {
            throw new Error(`Draco attribute ${target.semantic} is missing or has an unexpected component count`);
          }
          const [type, width] = components[target.componentType];
          const elementBytes = width * target.components;
          const byteLength = request.pointCount * elementBytes;
          withMemory(byteLength, pointer => {
            if (!decoder.GetAttributeDataArrayForAllPoints(geometry, attribute, type, byteLength, pointer)) {
              throw new Error(`Draco could not extract attribute ${target.semantic}`);
            }
            const data = module.HEAPU8.subarray(pointer, pointer + byteLength);
            if (elementBytes === target.byteStride) {
              target.bytes.set(data);
              return;
            }
            for (let row = 0; row < request.pointCount; row++) {
              const offset = row * elementBytes;
              target.bytes.set(data.subarray(offset, offset + elementBytes), row * target.byteStride);
            }
          });
        }
      } finally {
        if (mesh) module.destroy(mesh);
        module.destroy(decoder);
      }
    },
  };
}
