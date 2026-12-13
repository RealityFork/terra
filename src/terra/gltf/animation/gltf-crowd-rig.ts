import { parseGLB } from '../glb.ts';
import { readAccessor } from '../gltf-accessor.ts';
import { parseSkinnedSceneGLB } from './gltf-skinned-scene.ts';

const noTrack = 0xffffffff;
const maxBytes = 16 * 1024 * 1024;

interface CrowdNode {
  children?: number[];
  matrix?: number[];
  translation?: number[];
  rotation?: number[];
  scale?: number[];
}

interface CrowdClip {
  name?: string;
  channels: { sampler: number; target: { node: number; path: 'translation' | 'rotation' | 'scale' } }[];
  samplers: { input: number; output: number; interpolation?: string }[];
}

/** Pack owned glTF keys and skeleton data. Sampling, hierarchy and deformation run together on WebGPU. */
export function prepareCrowdRig(glb: ArrayBuffer, names: readonly [string, string]) {
  if (glb.byteLength > maxBytes) throw new RangeError('Crowd asset exceeds its input budget');
  const { json, bin } = parseGLB(glb);
  const definitions = json.nodes as CrowdNode[] | undefined;
  const clips = json.animations as CrowdClip[] | undefined;
  if (!bin || !definitions?.length || definitions.length > 256 || !clips?.length) {
    throw new Error('Crowd assets require embedded data, animation and at most 256 rig nodes');
  }
  const selected = names.map(name => clips.findIndex(clip => clip.name === name));
  if (selected.some(index => index === -1)) throw new Error('Crowd asset is missing a requested clip');
  const parsed = parseSkinnedSceneGLB(glb, { maxDecodedBytes: maxBytes, maxOutputBytes: maxBytes });
  const mesh = parsed.meshInstances[0];
  const primitive = mesh?.primitives[0];
  if (parsed.meshInstances.length !== 1 || mesh?.primitives.length !== 1 || !primitive?.texcoords0 ||
    primitive.material.parameters.alphaMode !== 'OPAQUE') {
    throw new Error('Crowd assets require one opaque skinned mesh with TEXCOORD_0');
  }

  const nodeCount = definitions.length;
  const nodeData = new ArrayBuffer(nodeCount * 128);
  const nodes = new Float32Array(nodeData);
  const nodeFlags = new Uint32Array(nodeData);
  const parents = new Uint32Array(nodeCount).fill(noTrack);
  definitions.forEach((node, index) => {
    for (const child of node.children ?? []) parents[child] = index;
  });
  let maxDepth = 0;
  definitions.forEach((node, index) => {
    let depth = 0;
    for (let parent = parents[index]!; parent !== noTrack; parent = parents[parent]!) {
      if (++depth >= nodeCount) throw new Error('Crowd rig contains a cyclic hierarchy');
    }
    maxDepth = Math.max(maxDepth, depth);
    const at = index * 32;
    if (node.matrix) nodes.set(node.matrix, at);
    nodes.set(node.translation ?? [0, 0, 0], at + 16);
    nodes.set(node.rotation ?? [0, 0, 0, 1], at + 20);
    nodes.set(node.scale ?? [1, 1, 1], at + 24);
    nodeFlags.set([parents[index]!, depth, Number(node.matrix !== undefined), 0], at + 28);
  });

  const tracks = new Uint32Array(selected.length * nodeCount * 4).fill(noTrack);
  const channels: number[] = [];
  const keys: number[] = [];
  const seen = new Map<string, number>();
  const components = { translation: 0, rotation: 1, scale: 2 } as const;
  selected.forEach((index, clipIndex) => {
    const clip = clips[index]!;
    for (const channel of clip.channels) {
      const sampler = clip.samplers[channel.sampler]!;
      const mode = sampler.interpolation ?? 'LINEAR';
      const component = components[channel.target.path];
      if (component === undefined || (mode !== 'STEP' && mode !== 'LINEAR')) {
        throw new Error('Crowd rigs support STEP and LINEAR translation, rotation and scale tracks');
      }
      const key = [sampler.input, sampler.output, mode, component].join('/');
      let track = seen.get(key);
      if (track === undefined) {
        const times = readAccessor(json, [bin], sampler.input, { maxDecodedBytes: maxBytes });
        const output = readAccessor(json, [bin], sampler.output, { maxDecodedBytes: maxBytes });
        const start = keys.length;
        for (const time of times.values) {
          const packed = Math.fround(time);
          if (!Number.isFinite(packed) || (keys.length > start && packed <= keys[keys.length - 1]!)) {
            throw new Error('Crowd key times must retain their order in Float32');
          }
          keys.push(packed);
        }
        const values = keys.length;
        const width = output.componentsPerElement;
        for (let row = 0; row < output.count; row++) {
          for (let lane = 0; lane < 4; lane++) {
            keys.push(lane < width ? output.values[row * width + lane]! : 0);
          }
        }
        if (keys.length * 4 > maxBytes) throw new Error('Crowd clip keys exceed their GPU budget');
        track = channels.length / 8;
        seen.set(key, track);
        channels.push(start, values, times.count, Number(mode === 'LINEAR'), Number(component === 1), 0, 0, 0);
      }
      tracks[(clipIndex * nodeCount + channel.target.node) * 4 + component] = track;
    }
  });

  const ranges = selected.flatMap(index => {
    const clip = parsed.animations.find(value => value.animationIndex === index)!;
    if (!(clip.duration > clip.startTime)) throw new Error('Crowd clips must span more than one instant');
    return [clip.startTime, clip.duration - clip.startTime];
  });
  const joints = new Uint32Array(mesh.skin.jointNodeIndices);
  const binds = new Float32Array(joints.length * 16);
  mesh.skin.inverseBindMatrices.forEach((matrix, index) => binds.set(matrix, index * 16));
  return { parsed, primitive, nodes, channels: new Uint32Array(channels), tracks,
    keys: new Float32Array(keys), joints, binds, ranges, nodeCount, maxDepth };
}
