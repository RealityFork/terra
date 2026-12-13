import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import { generateGltfTangents } from '../../gltf/gltf-tangents.ts';

export function validateNormalTexturePrimitive(
  primitive: StaticPrimitive,
  allowGeneratedTangents: boolean,
): Float32Array | undefined {
  const label = `mesh ${primitive.meshIndex} / primitive ${primitive.primitiveIndex}`;
  const positionCount = primitive.positions.length / 3;
  const normalAttribute = primitive.attributes.NORMAL;
  const tangentAttribute = primitive.attributes.TANGENT;
  const uvAttribute = primitive.attributes.TEXCOORD_0;
  if (!uvAttribute || uvAttribute.count !== positionCount || uvAttribute.componentsPerElement !== 2) {
    throw new Error(`${label} uses normalTexture but has no valid TEXCOORD_0 VEC2 attribute.`);
  }
  if (!normalAttribute || primitive.normals === null ||
      normalAttribute.count !== positionCount || normalAttribute.componentsPerElement !== 3 ||
      normalAttribute.componentType !== 5126 || normalAttribute.normalized) {
    throw new Error(`${label} uses normalTexture but requires an explicit FLOAT VEC3 NORMAL matching POSITION.`);
  }
  const validFloatUv = uvAttribute.componentType === 5126 && !uvAttribute.normalized;
  const validNormalizedUv = (uvAttribute.componentType === 5121 || uvAttribute.componentType === 5123) && uvAttribute.normalized;
  if (!validFloatUv && !validNormalizedUv) {
    throw new Error(`${label} uses normalTexture but TEXCOORD_0 must be FLOAT or normalized unsigned integer VEC2.`);
  }

  let generated: Float32Array | undefined;
  let tangentValues: ArrayLike<number>;
  if (!tangentAttribute) {
    if (!allowGeneratedTangents) {
      throw new Error(`${label} uses normalTexture but has no TANGENT; enable the experimental tangent-generation option to proceed.`);
    }
    try {
      generated = generateGltfTangents({
        positions: primitive.positions,
        normals: primitive.normals,
        texcoords: uvAttribute.values,
        indices: primitive.indices,
      });
    } catch (error) {
      throw new Error(`${label} experimental tangent generation failed: ${error instanceof Error ? error.message : String(error)}`);
    }
    tangentValues = generated;
  } else {
    if (tangentAttribute.count !== positionCount || tangentAttribute.componentsPerElement !== 4 ||
        tangentAttribute.componentType !== 5126 || tangentAttribute.normalized ||
        tangentAttribute.values.length !== positionCount * 4) {
      throw new Error(`${label} uses normalTexture but requires an explicit unnormalized FLOAT VEC4 TANGENT matching POSITION.`);
    }
    tangentValues = tangentAttribute.values;
  }

  const tangentSigns = new Int8Array(positionCount);
  for (let vertex = 0; vertex < positionCount; vertex += 1) {
    const normalOffset = vertex * 3;
    const tangentOffset = vertex * 4;
    const nx = primitive.normals[normalOffset]!;
    const ny = primitive.normals[normalOffset + 1]!;
    const nz = primitive.normals[normalOffset + 2]!;
    const tx = tangentValues[tangentOffset]!;
    const ty = tangentValues[tangentOffset + 1]!;
    const tz = tangentValues[tangentOffset + 2]!;
    const handedness = tangentValues[tangentOffset + 3]!;
    const normalLength = Math.hypot(nx, ny, nz);
    const tangentLength = Math.hypot(tx, ty, tz);
    if (![nx, ny, nz, tx, ty, tz, handedness, normalLength, tangentLength].every(Number.isFinite) ||
        normalLength <= 1e-8 || Math.abs(tangentLength - 1) > 0.05 ||
        Math.abs(Math.abs(handedness) - 1) > 1e-3) {
      throw new Error(`${label} contains an invalid TANGENT frame at vertex ${vertex}; xyz must be unit length and w must be +1 or -1.`);
    }
    const orthogonality = (nx * tx + ny * ty + nz * tz) / normalLength;
    if (Math.abs(orthogonality) > 0.05) {
      throw new Error(`${label} TANGENT at vertex ${vertex} is inconsistent with NORMAL (not orthogonal).`);
    }
    tangentSigns[vertex] = handedness < 0 ? -1 : 1;
  }

  for (let triangle = 0; triangle < primitive.indices.length; triangle += 3) {
    const sign = tangentSigns[primitive.indices[triangle]!]!;
    if (tangentSigns[primitive.indices[triangle + 1]!] !== sign ||
        tangentSigns[primitive.indices[triangle + 2]!] !== sign) {
      throw new Error(`${label} has inconsistent TANGENT handedness within triangle ${triangle / 3}.`);
    }
  }
  return generated;
}



/** Validates normal-mapped primitives and prepares optional generated tangents before GPU allocation. */
export function prepareViewerNormalMappedTangents(input: {
  readonly primitives: ReadonlySet<StaticPrimitive>;
  readonly hasTextureScene: boolean;
  readonly allowGeneratedTangents: boolean;
  usesNormalTexture(primitive: StaticPrimitive): boolean;
}): { readonly tangents: Map<StaticPrimitive, Float32Array>; readonly generatedCount: number } {
  const tangents = new Map<StaticPrimitive, Float32Array>();
  let generatedCount = 0;
  if (input.hasTextureScene) {
    for (const primitive of input.primitives) {
      if (!input.usesNormalTexture(primitive)) continue;
      const generated = validateNormalTexturePrimitive(primitive, input.allowGeneratedTangents);
      if (generated) { tangents.set(primitive, generated); generatedCount += 1; }
    }
  }
  return { tangents, generatedCount };
}
