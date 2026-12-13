import { parseGLB } from '../../../../src/terra/gltf/glb.ts';
import { KHR_LIGHTS_PUNCTUAL } from '../../../../src/terra/gltf/lighting/gltf-punctual-lights.ts';

function align4(value: number): number {
  return Math.ceil(value / 4) * 4;
}

function appendFloat32(target: number[], values: readonly number[]): void {
  for (const value of values) target.push(value);
}

function addQuad(
  positions: number[],
  normals: number[],
  indices: number[],
  corners: readonly (readonly [number, number, number])[],
  normal: readonly [number, number, number],
): void {
  if (corners.length !== 4) throw new Error('A demo quad must have four corners');
  const start = positions.length / 3;
  for (const corner of corners) {
    appendFloat32(positions, corner);
    appendFloat32(normals, normal);
  }
  indices.push(start, start + 1, start + 2, start, start + 2, start + 3);
}

function buildDemoGeometry(): { positions: Float32Array; normals: Float32Array; indices: Uint16Array } {
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];

  // Floor and back wall give the three distinct light types visible surfaces to illuminate.
  addQuad(positions, normals, indices, [
    [-4, 0, -3], [-4, 0, 3], [4, 0, 3], [4, 0, -3],
  ], [0, 1, 0]);
  addQuad(positions, normals, indices, [
    [-4, 0, -3], [4, 0, -3], [4, 4, -3], [-4, 4, -3],
  ], [0, 0, 1]);

  // A six-sided center block makes range and cone falloff easier to see than a single plane.
  const x0 = -0.55, x1 = 0.55, y0 = 0, y1 = 1.35, z0 = -0.55, z1 = 0.55;
  addQuad(positions, normals, indices, [[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]], [0,0,1]);
  addQuad(positions, normals, indices, [[x1,y0,z0],[x0,y0,z0],[x0,y1,z0],[x1,y1,z0]], [0,0,-1]);
  addQuad(positions, normals, indices, [[x1,y0,z1],[x1,y0,z0],[x1,y1,z0],[x1,y1,z1]], [1,0,0]);
  addQuad(positions, normals, indices, [[x0,y0,z0],[x0,y0,z1],[x0,y1,z1],[x0,y1,z0]], [-1,0,0]);
  addQuad(positions, normals, indices, [[x0,y1,z1],[x1,y1,z1],[x1,y1,z0],[x0,y1,z0]], [0,1,0]);
  addQuad(positions, normals, indices, [[x0,y0,z0],[x1,y0,z0],[x1,y0,z1],[x0,y0,z1]], [0,-1,0]);

  if (positions.length / 3 > 0xffff) throw new Error('Demo geometry exceeds its u16 index format');
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    indices: new Uint16Array(indices),
  };
}

function writeBytes(target: Uint8Array, offset: number, bytes: Uint8Array): void {
  target.set(bytes, offset);
}

/** Example values for a later viewer check. Intensities use glTF photometric units and ranges are metres. */
export const TERRA_PUNCTUAL_LIGHT_DEMO_PARAMETERS = Object.freeze({
  rootTranslation: Object.freeze([0.25, 0.1, 0] as const),
  lights: Object.freeze([
    Object.freeze({
      node: 'Warm directional key',
      type: 'directional' as const,
      color: Object.freeze([1, 0.72, 0.48] as const),
      intensity: 2.4,
      expectedWorldDirection: Object.freeze([0, -Math.SQRT1_2, -Math.SQRT1_2] as const),
      range: 'unbounded',
    }),
    Object.freeze({
      node: 'Cool point fill',
      type: 'point' as const,
      color: Object.freeze([0.48, 0.68, 1] as const),
      intensity: 85,
      expectedWorldPosition: Object.freeze([2.25, 2.1, 2] as const),
      range: 6,
    }),
    Object.freeze({
      node: 'Amber spot rim',
      type: 'spot' as const,
      color: Object.freeze([1, 0.34, 0.12] as const),
      intensity: 120,
      expectedWorldPosition: Object.freeze([-1.75, 3.1, 2] as const),
      expectedWorldDirection: Object.freeze([0, -Math.sqrt(3) / 2, -0.5] as const),
      range: 7,
      innerConeAngle: 0.18,
      outerConeAngle: 0.55,
    }),
  ]),
  suggestedChecks: Object.freeze([
    'Toggle each source independently, then enable all three to inspect linear-space accumulation.',
    'Move the point fill across its 6 m range boundary and verify the bounded cutoff.',
    'Move a surface point through the spot inner cone, penumbra, and outer cutoff.',
    'Inspect the center block and back wall for distinct directional, point, and spot contributions.',
  ]),
});

function packGlb(document: Record<string, unknown>, binary: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.length);
  const binLength = align4(binary.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const output = new Uint8Array(totalLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonLength);
  writeBytes(output, 20, json);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  writeBytes(output, binHeader + 8, binary);
  return output;
}

/**
 * Build a self-contained static GLB with a floor, back wall, center block and
 * three node-bound KHR_lights_punctual lights. It is data for later viewer QA;
 * no renderer or viewer support is implied.
 */
export function buildTerraPunctualLightDemoGlb(): Uint8Array {
  const geometry = buildDemoGeometry();
  const offsets = {
    positions: 0,
    normals: geometry.positions.byteLength,
    indices: geometry.positions.byteLength + geometry.normals.byteLength,
  };
  const rawBinaryLength = offsets.indices + geometry.indices.byteLength;
  const binary = new Uint8Array(align4(rawBinaryLength));
  binary.set(new Uint8Array(geometry.positions.buffer), offsets.positions);
  binary.set(new Uint8Array(geometry.normals.buffer), offsets.normals);
  binary.set(new Uint8Array(geometry.indices.buffer), offsets.indices);

  const positions = Array.from(geometry.positions);
  const min: number[] = [Infinity, Infinity, Infinity];
  const max: number[] = [-Infinity, -Infinity, -Infinity];
  for (let vertex = 0; vertex < positions.length; vertex += 3) {
    for (let axis = 0; axis < 3; axis += 1) {
      min[axis] = Math.min(min[axis]!, positions[vertex + axis]!);
      max[axis] = Math.max(max[axis]!, positions[vertex + axis]!);
    }
  }
  const document: Record<string, unknown> = {
    asset: { version: '2.0', generator: 'Terra punctual-light demo fixture' },
    extensionsUsed: [KHR_LIGHTS_PUNCTUAL],
    extensions: {
      [KHR_LIGHTS_PUNCTUAL]: {
        lights: [
          { name: 'Warm directional key', type: 'directional', color: [1, 0.72, 0.48], intensity: 2.4 },
          { name: 'Cool point fill', type: 'point', color: [0.48, 0.68, 1], intensity: 85, range: 6 },
          {
            name: 'Amber spot rim', type: 'spot', color: [1, 0.34, 0.12], intensity: 120, range: 7,
            spot: { innerConeAngle: 0.18, outerConeAngle: 0.55 },
          },
        ],
      },
    },
    scene: 0,
    scenes: [{ name: 'Punctual light QA', nodes: [0] }],
    nodes: [
      { name: 'Fixture root', translation: [0.25, 0.1, 0], children: [1, 2, 3, 4] },
      { name: 'Static light test geometry', mesh: 0 },
      {
        name: 'Warm directional key', rotation: [-Math.sin(Math.PI / 8), 0, 0, Math.cos(Math.PI / 8)],
        extensions: { [KHR_LIGHTS_PUNCTUAL]: { light: 0 } },
      },
      {
        name: 'Cool point fill', translation: [2, 2, 2],
        extensions: { [KHR_LIGHTS_PUNCTUAL]: { light: 1 } },
      },
      {
        name: 'Amber spot rim', translation: [-2, 3, 2],
        rotation: [-0.5, 0, 0, Math.sqrt(3) / 2],
        extensions: { [KHR_LIGHTS_PUNCTUAL]: { light: 2 } },
      },
    ],
    meshes: [{
      name: 'Floor, back wall and center block',
      primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0, mode: 4 }],
    }],
    materials: [{
      name: 'Neutral matte test surface',
      pbrMetallicRoughness: {
        baseColorFactor: [0.68, 0.72, 0.78, 1],
        metallicFactor: 0,
        roughnessFactor: 0.82,
      },
    }],
    buffers: [{ byteLength: rawBinaryLength }],
    bufferViews: [
      { buffer: 0, byteOffset: offsets.positions, byteLength: geometry.positions.byteLength, target: 34962 },
      { buffer: 0, byteOffset: offsets.normals, byteLength: geometry.normals.byteLength, target: 34962 },
      { buffer: 0, byteOffset: offsets.indices, byteLength: geometry.indices.byteLength, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: geometry.positions.length / 3, type: 'VEC3', min, max },
      { bufferView: 1, componentType: 5126, count: geometry.normals.length / 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5123, count: geometry.indices.length, type: 'SCALAR' },
    ],
  };
  return packGlb(document, binary);
}

/**
 * Build the same static sample with core LINEAR translation animation for the
 * point and spot light parents. The extension bindings remain on child nodes,
 * so the generated document is valid for existing core TRS animation helpers.
 * At t=0 lights match the static sample; at t=1 point and spot have moved.
 */
export function buildTerraPunctualLightAnimatedDemoGlb(): Uint8Array {
  const parsed = parseGLB(buildTerraPunctualLightDemoGlb());
  if (!parsed.bin) throw new Error('Punctual demo source GLB must contain a BIN chunk');
  const document = structuredClone(parsed.json) as unknown as Record<string, unknown>;
  const nodes = document.nodes as Array<Record<string, unknown>>;
  nodes[0]!.children = [1, 2, 5, 6];
  nodes[3]!.translation = [0, 0, 0];
  nodes[4]!.translation = [0, 0, 0];
  nodes.push(
    { name: 'Animated point light root', translation: [2, 2, 2], children: [3] },
    { name: 'Animated spot light root', translation: [-2, 3, 2], children: [4] },
  );

  const timeValues = new Float32Array([0, 1]);
  const pointTranslations = new Float32Array([2, 2, 2, 0, 2, 2]);
  const spotTranslations = new Float32Array([-2, 3, 2, 1, 3, 2]);
  const offsets = {
    times: parsed.bin.byteLength,
    point: parsed.bin.byteLength + timeValues.byteLength,
    spot: parsed.bin.byteLength + timeValues.byteLength + pointTranslations.byteLength,
  };
  const rawBinaryLength = offsets.spot + spotTranslations.byteLength;
  const binary = new Uint8Array(align4(rawBinaryLength));
  binary.set(parsed.bin, 0);
  binary.set(new Uint8Array(timeValues.buffer), offsets.times);
  binary.set(new Uint8Array(pointTranslations.buffer), offsets.point);
  binary.set(new Uint8Array(spotTranslations.buffer), offsets.spot);

  const buffers = document.buffers as Array<Record<string, unknown>>;
  buffers[0]!.byteLength = rawBinaryLength;
  const bufferViews = document.bufferViews as Array<Record<string, unknown>>;
  bufferViews.push(
    { buffer: 0, byteOffset: offsets.times, byteLength: timeValues.byteLength },
    { buffer: 0, byteOffset: offsets.point, byteLength: pointTranslations.byteLength },
    { buffer: 0, byteOffset: offsets.spot, byteLength: spotTranslations.byteLength },
  );
  const accessors = document.accessors as Array<Record<string, unknown>>;
  accessors.push(
    { bufferView: 3, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [1] },
    { bufferView: 4, componentType: 5126, count: 2, type: 'VEC3' },
    { bufferView: 5, componentType: 5126, count: 2, type: 'VEC3' },
  );
  document.animations = [{
    name: 'Move point and spot lights',
    samplers: [
      { input: 3, output: 4, interpolation: 'LINEAR' },
      { input: 3, output: 5, interpolation: 'LINEAR' },
    ],
    channels: [
      { sampler: 0, target: { node: 5, path: 'translation' } },
      { sampler: 1, target: { node: 6, path: 'translation' } },
    ],
  }];
  return packGlb(document, binary);
}
