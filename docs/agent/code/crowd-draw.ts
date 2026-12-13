import {
  createTerraGpuCrowd, TERRA_CROWD_INSTANCE_FLOATS, type TerraCrowdAsset, type TerraCrowdDraw,
} from '@realityfork/terra/render';

type Actor = {
  position: readonly [number, number, number];
  yaw: number;
  phaseSlot: number;
  contactBlend: number;
};

export async function makeCrowdDraw(device: GPUDevice, asset: TerraCrowdAsset) {
  const crowd = await createTerraGpuCrowd(device, [asset]);
  const rows = new Float32Array(asset.capacity * TERRA_CROWD_INSTANCE_FLOATS);

  function writeActor(index: number, actor: Actor) {
    const start = index * TERRA_CROWD_INSTANCE_FLOATS;
    rows[start] = actor.position[0];
    rows[start + 1] = actor.position[1];
    rows[start + 2] = actor.position[2];
    rows[start + 3] = actor.yaw;
    rows[start + 4] = 1; // Uniform scale
    rows[start + 5] = actor.phaseSlot;
    rows[start + 6] = actor.contactBlend;
    rows[start + 7] = 0; // Pitch
    rows.fill(1, start + 8, start + 11); // Linear RGB tint
    rows[start + 11] = 0; // Flash
  }

  return {
    prepare(encoder: GPUCommandEncoder, seconds: number, full: readonly Actor[], distant: readonly Actor[]) {
      if (full.length + distant.length > asset.capacity) throw new RangeError('Crowd capacity exceeded');
      if (distant.length && !asset.distantIndices) throw new Error('Provide a distant mesh before using its LOD');
      full.forEach((actor, index) => writeActor(index, actor));
      distant.forEach((actor, index) => writeActor(full.length + index, actor));
      crowd.updateGroup(0, rows, full.length, distant.length);
      crowd.setTime(seconds);
      crowd.encodeAnimation(encoder, device);
    },
    draw(pass: GPURenderPassEncoder, frame: Parameters<TerraCrowdDraw['draw']>[1]) {
      crowd.draw(pass, frame);
    },
    stats: () => crowd.stats,
    dispose: () => crowd.dispose(),
  };
}
