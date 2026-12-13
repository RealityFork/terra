import type { TerraStaticGlbRenderer } from '@realityfork/terra/render';

/** Requires a mixed renderer and unique IDs within it. The group owns its asset and placements. */
export async function placeStaticProps(
  renderer: TerraStaticGlbRenderer, assetId: string, bytes: Uint8Array,
  transforms: readonly ArrayLike<number>[],
) {
  const asset = await renderer.loadSceneAsset(assetId, { kind: 'glb', bytes });
  try {
    const handles = renderer.applySceneInstanceChanges({
      creates: transforms.map((worldMatrix, i) => ({ id: assetId + '/' + i, asset, worldMatrix })),
    });
    let released: Promise<void> | undefined;
    function moveMany(changes: readonly { index: number; worldMatrix: ArrayLike<number> }[]) {
      const updates = changes.map(({ index, worldMatrix }) => {
        const handle = handles[index];
        if (released || !handle) throw new RangeError('Unknown or retired placement');
        return { handle, worldMatrix };
      });
      if (updates.length) renderer.applySceneInstanceChanges({ updates });
    }
    return {
      moveMany,
      move(index: number, worldMatrix: ArrayLike<number>) {
        moveMany([{ index, worldMatrix }]);
      },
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
