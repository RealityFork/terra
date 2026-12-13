import { parseGltfPunctualLights, type PunctualLightParseResult } from '../../gltf/lighting/gltf-punctual-lights.ts';
import type { ImportedGltfScene } from '../../gltf/gltf-scene.ts';
import { transformPunctualLightNode } from '../../lighting/punctual-light-transform.ts';
import { packTerraPatchGiPbrDirectLights, snapshotTerraPatchGiPbrBridgeLightOptions } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import type { ViewerPatchGiDirectLight } from '../../viewer/viewer-patch-gi-scene-adapter.ts';

/** Build a validated, bounded light packet for the selected scene's current node pose. */
export function prepareTerraStaticGltfLights(document: unknown, scene: ImportedGltfScene) {
  return prepareTerraStaticGltfLightsFromParsed(parseGltfPunctualLights(document), scene);
}

/** Reuse parsed descriptors when resampling the same scene's node transforms. */
export function prepareTerraStaticGltfLightsFromParsed(parsed: PunctualLightParseResult, scene: ImportedGltfScene) {
  const lights: ViewerPatchGiDirectLight[] = [];
  for (const binding of parsed.nodeBindings) {
    const node = scene.getNode(binding.nodeIndex);
    if (!node) continue;
    const source = binding.light;
    const matrix = node.worldMatrix;
    if (source.type === 'point') {
      const intensity = source.color.map(component => component * source.intensity) as [number, number, number];
      lights.push({ kind: 'point', light: { position: [matrix[12]!, matrix[13]!, matrix[14]!], intensity, range: source.range } });
    } else {
      const transform = transformPunctualLightNode(matrix);
      if (source.type === 'directional') {
        const irradiance = source.color.map(component => component * source.intensity) as [number, number, number];
        const directionToLight = transform.direction.map(component => -component) as [number, number, number];
        lights.push({ kind: 'directional', light: { directionToLight, irradiance } });
      } else {
        lights.push({ kind: 'spot', light: {
          type: 'spot', position: transform.position, emissionDirection: transform.direction,
          color: source.color, intensity: source.intensity, range: source.range,
          innerConeAngle: source.spot!.innerConeAngle, outerConeAngle: source.spot!.outerConeAngle,
        } });
      }
    }
  }
  const snapshot = snapshotTerraPatchGiPbrBridgeLightOptions({ directLights: lights }, true).directLights!;
  return { lights: snapshot, packet: packTerraPatchGiPbrDirectLights(snapshot) };
}
