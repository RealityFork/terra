/**
 * Self-authored GLB fixture used by the viewer's experimental attribute-aware LOD demo.
 * It is deliberately generated in production source so the viewer and regression tests
 * consume the same bytes without importing code from tests.
 */
export function createViewerAttributeAwareLodFixtureGlb(): Uint8Array {
  const size = 12;
  const positions: number[] = [];
  const normals: number[] = [];
  const texcoords: number[] = [];
  const colors: number[] = [];
  const indices: number[] = [];
  const left: number[][] = [];
  const right: number[][] = [];
  const middle = Math.floor((size - 1) / 2);

  const normalize3 = (x: number, y: number, z: number): readonly [number, number, number] => {
    const length = Math.hypot(x, y, z);
    return [x / length, y / length, z / length];
  };
  const addVertex = (x: number, y: number, rightChart: boolean): number => {
    const id = positions.length / 3;
    const u = x / (size - 1), v = y / (size - 1);
    const px = x - (size - 1) / 2, py = y - (size - 1) / 2;
    const z = 0.18 * Math.sin(x * 0.64) * Math.cos(y * 0.51);
    const dzdx = 0.18 * 0.64 * Math.cos(x * 0.64) * Math.cos(y * 0.51);
    const dzdy = -0.18 * 0.51 * Math.sin(x * 0.64) * Math.sin(y * 0.51);
    const normal = normalize3(-dzdx, -dzdy, 1);
    positions.push(px, py, z);
    normals.push(...normal);
    texcoords.push(u + (rightChart ? 0.45 : 0), v);
    colors.push(0.55 + 0.42 * u, 0.5 + 0.4 * v, rightChart ? 0.95 : 0.48, 1);
    return id;
  };

  for (let y = 0; y < size; y += 1) {
    left[y] = [];
    right[y] = [];
    for (let x = 0; x <= middle; x += 1) left[y]![x] = addVertex(x, y, false);
    for (let x = middle; x < size; x += 1) right[y]![x] = addVertex(x, y, true);
  }
  for (let y = 0; y < size - 1; y += 1) {
    for (let x = 0; x < middle; x += 1) {
      const a = left[y]![x]!, b = left[y]![x + 1]!, d = left[y + 1]![x]!, c = left[y + 1]![x + 1]!;
      indices.push(a, b, c, a, c, d);
    }
    for (let x = middle; x < size - 1; x += 1) {
      const a = right[y]![x]!, b = right[y]![x + 1]!, d = right[y + 1]![x]!, c = right[y + 1]![x + 1]!;
      indices.push(a, b, c, a, c, d);
    }
  }

  const positionValues = new Float32Array(positions);
  const arrays = [
    { values: positionValues, components: 3, type: 'VEC3', componentType: 5126, target: 34962 },
    { values: new Float32Array(normals), components: 3, type: 'VEC3', componentType: 5126, target: 34962 },
    { values: new Float32Array(texcoords), components: 2, type: 'VEC2', componentType: 5126, target: 34962 },
    { values: new Float32Array(colors), components: 4, type: 'VEC4', componentType: 5126, target: 34962 },
    { values: new Uint32Array(indices), components: 1, type: 'SCALAR', componentType: 5125, target: 34963 },
  ] as const;
  const vertexCount = positionValues.length / 3;
  const positionMin = [Infinity, Infinity, Infinity];
  const positionMax = [-Infinity, -Infinity, -Infinity];
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    for (let component = 0; component < 3; component += 1) {
      const value = positionValues[vertex * 3 + component]!;
      positionMin[component] = Math.min(positionMin[component]!, value);
      positionMax[component] = Math.max(positionMax[component]!, value);
    }
  }

  let binaryLength = 0;
  for (const entry of arrays) binaryLength += entry.values.byteLength;
  const binary = new Uint8Array(binaryLength);
  const binaryView = new DataView(binary.buffer);
  const bufferViews: { buffer: number; byteOffset: number; byteLength: number; target: number }[] = [];
  const accessors: Record<string, unknown>[] = [];
  let byteOffset = 0;
  arrays.forEach((entry, accessorIndex) => {
    const { values, components, type, componentType, target } = entry;
    bufferViews.push({ buffer: 0, byteOffset, byteLength: values.byteLength, target });
    if (componentType === 5126) {
      const floats = values as Float32Array;
      for (let index = 0; index < floats.length; index += 1) {
        binaryView.setFloat32(byteOffset + index * 4, floats[index]!, true);
      }
    } else {
      const integers = values as Uint32Array;
      for (let index = 0; index < integers.length; index += 1) {
        binaryView.setUint32(byteOffset + index * 4, integers[index]!, true);
      }
    }
    const accessor: Record<string, unknown> = {
      bufferView: accessorIndex,
      componentType,
      count: values.length / components,
      type,
    };
    if (accessorIndex === 0) {
      accessor.min = positionMin;
      accessor.max = positionMax;
    }
    accessors.push(accessor);
    byteOffset += values.byteLength;
  });

  const json = new TextEncoder().encode(JSON.stringify({
    asset: { version: '2.0', generator: 'Terra self-authored attribute-aware LOD fixture' },
    scene: 0,
    scenes: [{ nodes: [0, 1] }],
    nodes: [
      { mesh: 0, translation: [0, 0, -18], name: 'Near LOD instance' },
      { mesh: 0, translation: [0, 0, -60], name: 'Far LOD instance' },
    ],
    meshes: [{
      name: 'Two-chart curved grid',
      primitives: [{
        attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2, COLOR_0: 3 },
        indices: 4,
        mode: 4,
      }],
    }],
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews,
    accessors,
  }));
  const jsonLength = (json.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binary.byteLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binary.byteLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}
