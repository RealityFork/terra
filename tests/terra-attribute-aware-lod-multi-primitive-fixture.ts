import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';

/** Two same-mesh primitives sharing charted geometry but carrying distinct glTF material indices. */
export function buildMultiMaterialPrimitiveGlb(): Uint8Array {
  const source = buildSharedAttributeAwareLodGlb();
  const sourceView = new DataView(source.buffer, source.byteOffset, source.byteLength);
  const jsonLength = sourceView.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(source.subarray(20, 20 + jsonLength)).trimEnd()) as {
    meshes: { primitives: Record<string, unknown>[] }[];
    materials?: unknown[];
    [key: string]: unknown;
  };
  const binHeader = 20 + jsonLength;
  const binLength = sourceView.getUint32(binHeader, true);
  const bin = source.slice(binHeader + 8, binHeader + 8 + binLength);
  const originalPrimitive = json.meshes[0]!.primitives[0]!;
  json.meshes[0]!.primitives = [
    { ...originalPrimitive, material: 0 },
    { ...originalPrimitive, material: 1 },
  ];
  json.materials = [
    { name: 'Warm chart material', pbrMetallicRoughness: { baseColorFactor: [1, 0.3, 0.2, 1] } },
    { name: 'Cool chart material', pbrMetallicRoughness: { baseColorFactor: [0.2, 0.5, 1, 1] } },
  ];

  const encodedJson = new TextEncoder().encode(JSON.stringify(json));
  const paddedJsonLength = (encodedJson.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + paddedJsonLength + 8 + bin.byteLength;
  const output = new Uint8Array(totalLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, paddedJsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + paddedJsonLength);
  output.set(encodedJson, 20);
  const outputBinHeader = 20 + paddedJsonLength;
  view.setUint32(outputBinHeader, bin.byteLength, true);
  view.setUint32(outputBinHeader + 4, 0x004e4942, true);
  output.set(bin, outputBinHeader + 8);
  return output;
}

/** Two differently transformed mesh instances; one material's primitive is a single triangle. */
export function buildMixedSmallPrimitiveGlb(): Uint8Array {
  const source = buildMultiMaterialPrimitiveGlb();
  const sourceView = new DataView(source.buffer, source.byteOffset, source.byteLength);
  const jsonLength = sourceView.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(source.subarray(20, 20 + jsonLength)).trimEnd());
  const primitives = json.meshes[0].primitives;
  const originalIndex = primitives[1].indices as number;
  json.accessors.push({ ...json.accessors[originalIndex], count: 3 });
  primitives[1].indices = json.accessors.length - 1;
  const binHeader = 20 + jsonLength;
  const binLength = sourceView.getUint32(binHeader, true);
  const binary = source.slice(binHeader + 8, binHeader + 8 + binLength);
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const padded = (encoded.byteLength + 3) & ~3;
  const output = new Uint8Array(12 + 8 + padded + 8 + binary.length);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, output.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + padded); output.set(encoded, 20);
  view.setUint32(20 + padded, binary.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  output.set(binary, 28 + padded);
  return output;
}
