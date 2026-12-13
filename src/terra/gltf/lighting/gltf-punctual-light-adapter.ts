import { parseGltfPunctualLights, type PunctualLight } from './gltf-punctual-lights.ts';
import { PunctualLightTransformError, transformPunctualLightNode } from '../../lighting/punctual-light-transform.ts';
import { evaluatePunctualLighting, PunctualLightingError, type DirectionalLighting, type PointLighting, type PunctualLighting, type SpotLighting } from '../../lighting/punctual-lighting.ts';

export class GltfPunctualLightAdapterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfPunctualLightAdapterError';
  }
}

export type PreparedWorldMatrices =
  | ReadonlyMap<number, ArrayLike<number>>
  | readonly (ArrayLike<number> | undefined)[];

function matrixForNode(
  matrices: PreparedWorldMatrices,
  nodeIndex: number,
): ArrayLike<number> | undefined {
  if (Array.isArray(matrices)) return matrices[nodeIndex];
  return (matrices as ReadonlyMap<number, ArrayLike<number>>).get(nodeIndex);
}

function adaptLight(light: PunctualLight, position: readonly [number, number, number], direction: readonly [number, number, number]): PunctualLighting {
  const common = { color: [light.color[0], light.color[1], light.color[2]] as const, intensity: light.intensity };
  if (light.type === 'directional') {
    const adapted: DirectionalLighting = { ...common, type: 'directional', emissionDirection: direction };
    return adapted;
  }
  if (light.type === 'point') {
    const adapted: PointLighting = {
      ...common, type: 'point', position,
      ...(light.range === undefined ? {} : { range: light.range }),
    };
    return adapted;
  }
  const spot = light.spot!;
  const adapted: SpotLighting = {
    ...common, type: 'spot', position, emissionDirection: direction,
    ...(light.range === undefined ? {} : { range: light.range }),
    innerConeAngle: spot.innerConeAngle,
    outerConeAngle: spot.outerConeAngle,
  };
  return adapted;
}

function pointPositionFromWorldMatrix(worldMatrix: ArrayLike<number>): readonly [number, number, number] {
  if (worldMatrix === null || typeof worldMatrix !== 'object' ||
      !Number.isSafeInteger(worldMatrix.length) || worldMatrix.length !== 16) {
    throw new GltfPunctualLightAdapterError('point-light world matrix must contain exactly 16 components');
  }
  for (let index = 0; index < 16; index += 1) {
    if (!Number.isFinite(worldMatrix[index])) {
      throw new GltfPunctualLightAdapterError(`point-light world matrix component ${index} must be finite`);
    }
  }
  if (worldMatrix[3] !== 0 || worldMatrix[7] !== 0 || worldMatrix[11] !== 0 || worldMatrix[15] !== 1) {
    throw new GltfPunctualLightAdapterError('point-light world matrix must be affine');
  }
  return [worldMatrix[12]!, worldMatrix[13]!, worldMatrix[14]!];
}

/**
 * Adapt parsed KHR_lights_punctual node bindings using caller-prepared node-to-world
 * matrices. This does not build a scene graph, compute matrices, or render. Each
 * binding becomes one evaluator input; unreferenced light definitions are omitted.
 * Point lights need only a finite affine matrix and use its translation; directional
 * and spot lights also require a non-sheared transform accepted by the direction helper.
 * Each binding receives its own color tuple. Output remains subject to the CPU
 * evaluator's numeric safety limits: coordinates, range, and intensity are capped
 * at 1e18, and computed RGB must remain finite as Float32.
 */
export function adaptGltfPunctualLights(
  document: unknown,
  worldMatrices: PreparedWorldMatrices,
): PunctualLighting[] {
  const parsed = parseGltfPunctualLights(document);
  if (!parsed.extensionSupport.canLoad) {
    throw new GltfPunctualLightAdapterError(
      `Cannot adapt lights while required extensions are unsupported: ${parsed.extensionSupport.unsupportedRequired.join(', ')}`,
    );
  }
  const adapted: PunctualLighting[] = [];
  for (const binding of parsed.nodeBindings) {
    const matrix = matrixForNode(worldMatrices, binding.nodeIndex);
    if (matrix === undefined) {
      throw new GltfPunctualLightAdapterError(
        `Missing precomputed world matrix for light node ${binding.nodeIndex}`,
      );
    }
    let position: readonly [number, number, number];
    let direction: readonly [number, number, number] = [0, 0, -1];
    if (binding.light.type === 'point') {
      position = pointPositionFromWorldMatrix(matrix);
    } else {
      let world;
      try {
        world = transformPunctualLightNode(matrix);
      } catch (error) {
        if (error instanceof PunctualLightTransformError) {
          throw new GltfPunctualLightAdapterError(
            `Cannot transform light node ${binding.nodeIndex}: ${error.message}`,
          );
        }
        throw error;
      }
      position = world.position;
      direction = world.direction;
    }
    const light = adaptLight(binding.light, position, direction);
    try {
      evaluatePunctualLighting(light, [0, 0, 0]);
    } catch (error) {
      if (error instanceof PunctualLightingError) {
        throw new GltfPunctualLightAdapterError(
          `Light node ${binding.nodeIndex} is outside the CPU evaluator's supported numeric range: ${error.message}`,
        );
      }
      throw error;
    }
    adapted.push(light);
  }
  return adapted;
}
