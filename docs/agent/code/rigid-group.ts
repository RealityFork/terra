import {
  createTerraPbrMaterial, Node, type TerraPbrMaterialOptions,
  type TerraProgrammaticMesh, type TerraStaticGlbRenderer,
} from '@realityfork/terra/render';

/** One geometry and material shared by caller-owned nodes. Use a unique id per live group. */
export async function attachRigidGroup(
  renderer: TerraStaticGlbRenderer, id: string, mesh: TerraProgrammaticMesh,
  material: TerraPbrMaterialOptions, nodes: readonly Node[],
) {
  if (!nodes.length) throw new RangeError('Provide at least one node');
  const source = new Node(id);
  const asset = await renderer.loadSceneAsset(id, {
    kind: 'programmatic',
    scene: {
      roots: [source], meshes: [mesh], materials: [createTerraPbrMaterial(material)],
      meshBindings: [{ node: source, meshIndex: 0, materialIndex: 0 }], lights: [],
    },
  });
  try {
    const handles = renderer.applySceneInstanceChanges({
      creates: nodes.map((node, i) => ({ id: id + '/' + i, asset, node })),
    });
    let released: Promise<void> | undefined;
    return {
      handles,
      dispose() {
        if (!released) {
          renderer.applySceneInstanceChanges({ removes: handles });
          released = renderer.releaseSceneAsset(asset);
        }
        return released;
      },
    };
  } catch (error) {
    await renderer.releaseSceneAsset(asset);
    throw error;
  }
}
