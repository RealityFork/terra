/**
 * Scene-scoped glTF morph-target detection.
 *
 * Unreferenced meshes do not make the selected scene a morph scene.
 * The document and imported scene are expected to have passed their normal
 * glTF structural validation before this helper is called.
 */
export function hasGltfMorphTargetsInScene(
  documentValue: unknown,
  meshInstances: readonly { readonly meshIndex: number }[],
): boolean {
  if (documentValue === null || typeof documentValue !== 'object' || Array.isArray(documentValue)) return false;
  const document = documentValue as { meshes?: unknown };
  const meshes = document.meshes;
  if (!Array.isArray(meshes)) return false;
  return meshInstances.some(({ meshIndex }) => {
    if (!Number.isSafeInteger(meshIndex) || meshIndex < 0) return false;
    const mesh = meshes[meshIndex];
    if (mesh === null || typeof mesh !== 'object' || Array.isArray(mesh)) return false;
    const primitives = (mesh as { primitives?: unknown }).primitives;
    if (!Array.isArray(primitives)) return false;
    return primitives.some((primitive) => {
      if (primitive === null || typeof primitive !== 'object' || Array.isArray(primitive)) return false;
      const targets = (primitive as { targets?: unknown }).targets;
      return Array.isArray(targets) && targets.length > 0;
    });
  });
}
