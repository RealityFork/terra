/**
 * Shared glTF 2.0 vertex attribute buffer layout validation.
 *
 * Returns the first diagnostic instead of throwing so each importing API can
 * preserve its own public error class. This validates attribute accessor
 * alignment and the mandatory stride for shared bufferViews; byte-level bounds
 * and component alignment remain the responsibility of readAccessor().
 */
type JsonRecord = Record<string, unknown>;

function object(value: unknown): JsonRecord | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as JsonRecord
    : null;
}

function objectArray(value: unknown, label: string): { values?: JsonRecord[]; error?: string } {
  if (!Array.isArray(value)) return { error: `${label} must be an array` };
  const values: JsonRecord[] = [];
  for (let index = 0; index < value.length; index += 1) {
    const item = object(value[index]);
    if (item === null) return { error: `${label}[${index}] must be an object` };
    values.push(item);
  }
  return { values };
}

function index(value: unknown, label: string): { value?: number; error?: string } {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    return { error: `${label} must be a non-negative safe integer` };
  }
  return { value };
}

/** Return a validation diagnostic, or null when every vertex layout is valid. */
export function gltfVertexAttributeLayoutError(
  document: unknown,
  meshes: readonly unknown[],
): string | null {
  const doc = object(document);
  if (doc === null) return 'glTF document must be an object';

  const parsedAccessors = doc.accessors === undefined
    ? { values: [] as JsonRecord[] }
    : objectArray(doc.accessors, 'accessors');
  if (parsedAccessors.error !== undefined) return parsedAccessors.error;
  const accessors = parsedAccessors.values!;

  const parsedViews = doc.bufferViews === undefined
    ? { values: [] as JsonRecord[] }
    : objectArray(doc.bufferViews, 'bufferViews');
  if (parsedViews.error !== undefined) return parsedViews.error;
  const bufferViews = parsedViews.values!;

  const accessorRefsByView = new Map<number, Set<number>>();
  for (let meshIndex = 0; meshIndex < meshes.length; meshIndex += 1) {
    const mesh = object(meshes[meshIndex]);
    if (mesh === null) return `meshes[${meshIndex}] must be an object`;
    if (mesh.primitives === undefined) continue;
    if (!Array.isArray(mesh.primitives)) return `meshes[${meshIndex}].primitives must be an array`;

    for (let primitiveIndex = 0; primitiveIndex < mesh.primitives.length; primitiveIndex += 1) {
      const primitiveLabel = `meshes[${meshIndex}].primitives[${primitiveIndex}]`;
      const primitive = object(mesh.primitives[primitiveIndex]);
      if (primitive === null) return `${primitiveLabel} must be an object`;
      if (primitive.attributes === undefined) continue;
      const attributes = object(primitive.attributes);
      if (attributes === null) return `${primitiveLabel}.attributes must be an object`;

      for (const [semantic, accessorRef] of Object.entries(attributes)) {
        const label = `${primitiveLabel}.attributes.${semantic}`;
        const parsedAccessorIndex = index(accessorRef, label);
        if (parsedAccessorIndex.error !== undefined) return parsedAccessorIndex.error;
        const accessorIndex = parsedAccessorIndex.value!;
        const accessor = accessors[accessorIndex];
        if (accessor === undefined) {
          return `${primitiveLabel} attribute ${semantic} references missing accessor ${accessorIndex}`;
        }
        if (accessor.bufferView !== undefined) {
          const parsedViewIndex = index(accessor.bufferView, `${label} accessor.bufferView`);
          if (parsedViewIndex.error !== undefined) return parsedViewIndex.error;
          const viewIndex = parsedViewIndex.value!;
          const view = bufferViews[viewIndex];
          if (view === undefined) {
            return `${primitiveLabel} attribute ${semantic} references missing bufferView ${viewIndex}`;
          }

          const parsedByteOffset = accessor.byteOffset === undefined
            ? { value: 0 }
            : index(accessor.byteOffset, `${label} accessor.byteOffset`);
          if (parsedByteOffset.error !== undefined) return parsedByteOffset.error;
          if (parsedByteOffset.value! % 4 !== 0) {
            return `${primitiveLabel} vertex attribute ${semantic} accessor.byteOffset must be aligned to four bytes`;
          }
          if (view.byteStride !== undefined) {
            const parsedStride = index(view.byteStride, `${label} bufferView.byteStride`);
            if (parsedStride.error !== undefined) return parsedStride.error;
            if (parsedStride.value! % 4 !== 0) {
              return `${primitiveLabel} vertex attribute ${semantic} bufferView.byteStride must be aligned to four bytes`;
            }
          }

          let refs = accessorRefsByView.get(viewIndex);
          if (refs === undefined) {
            refs = new Set<number>();
            accessorRefsByView.set(viewIndex, refs);
          }
          refs.add(accessorIndex);
        }

        const sparse = object(accessor.sparse);
        const sparseValues = sparse === null ? null : object(sparse.values);
        if (sparseValues !== null && sparseValues !== undefined && sparseValues.byteOffset !== undefined) {
          const sparseOffset = index(sparseValues.byteOffset, `${label} accessor.sparse.values.byteOffset`);
          if (sparseOffset.error !== undefined) return sparseOffset.error;
          if (sparseOffset.value! % 4 !== 0) {
            return `${primitiveLabel} vertex attribute ${semantic} accessor.sparse.values.byteOffset must be aligned to four bytes`;
          }
        }
      }
    }
  }

  for (const [viewIndex, accessorRefs] of accessorRefsByView) {
    if (accessorRefs.size < 2) continue;
    if (bufferViews[viewIndex]!.byteStride === undefined) {
      return `bufferViews[${viewIndex}] is shared by multiple vertex attribute accessors and must define byteStride`;
    }
  }
  return null;
}
