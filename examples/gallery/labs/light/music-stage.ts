import { sampleMusicPose } from './music-score.ts';
import type { Frame } from './reference/cameraRig.js';
import { CONFIG } from './reference/config.js';
import type { MusicClock } from './music-channel.ts';
import type { createTerraDustSimulation } from './reference/dustSimulation.js';
import type { OrbSim } from './reference/orbSim.js';
import type { SwarmSim } from './reference/swarmSim.js';

const step = 1 / 60;
const warmupSteps = 36;
const maxStepsPerFrame = 12;
type DustSimulation = Awaited<ReturnType<typeof createTerraDustSimulation>>;

export function createMusicStage(transport: MusicClock, orb: OrbSim, swarm: SwarmSim, dust: DustSimulation) {
  const liveArrays = [swarm.cubes.pos, swarm.cubes.vel, swarm.cubes.rot, swarm.cubes.ang];
  const cubeSeed = liveArrays.map(array => array.slice());
  let cursor = 0;
  let revision = transport.revision;
  let previous: [number, number, number] | undefined;

  function reset(target: number) {
    for (const [index, array] of liveArrays.entries()) array.set(cubeSeed[index]!);
    dust.reset();
    cursor = Math.max(0, target - warmupSteps);
    previous = undefined;
  }

  function advance(frame: Frame) {
    const time = Math.min(transport.score.duration, transport.time);
    const target = Math.floor(time / step + 1e-6);
    if (transport.revision !== revision || target < cursor || target - cursor > 90) {
      revision = transport.revision;
      reset(target);
    }

    const { score } = transport;
    previous ??= sampleMusicPose(score, cursor * step, frame).position;
    const end = Math.min(target, cursor + maxStepsPerFrame);
    while (cursor < end) {
      const tickTime = ++cursor * step;
      const pose = sampleMusicPose(score, tickTime, frame);
      const [x, y, z] = pose.position;
      const [oldX, oldY, oldZ] = previous;
      const light = {
        position: { x, y, z },
        previous: { x: oldX, y: oldY, z: oldZ },
        velocity: { x: (x - oldX) / step, y: (y - oldY) / step, z: (z - oldZ) / step },
        shieldRadius: pose.shield,
        wakeGain: pose.wake,
      };
      swarm.update(step, tickTime, light);
      dust.step(step, tickTime, light);
      previous = pose.position;
    }

    // Camera and visible core follow the media clock even if a slow frame delays a particle step.
    const sampled = sampleMusicPose(score, time, frame);
    [orb.position.x, orb.position.y, orb.position.z] = sampled.position;
    orb.intensityFactor = sampled.light;
    swarm.reveal = Math.min(1, .38 + time * .25);
    orb.shieldScale = sampled.shield;
    swarm.pixelSize = frame.pixelSize * Math.tan(sampled.fov * Math.PI / 360) / Math.tan(CONFIG.camera.fov * Math.PI / 360);
    return { pose: sampled, time, simulationTime: cursor * step, frameIndex: cursor };
  }

  return { advance };
}
