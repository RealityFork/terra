import {
  createTerraStaticGlbRenderer, terraFitCameraBounds, terraOrbitPerspectiveFrame,
  createCursorWorldRay, invertWebGpuViewProjection, type WorldRay,
  type Node, type TerraPbrMaterialOptions, type TerraProgrammaticMesh, type TerraStaticGlbRendererDirectLight,
  type TerraStaticGlbRenderer, type TerraStaticGlbRendererOptions, type TerraStaticGlbRendererDirectFrameOptions,
} from '@realityfork/terra/render';
import { atmosphere, bank } from './atmosphere';
import { attachRigidGroup } from '../../docs/agent/code/rigid-group';

export type Vec3 = [number, number, number];
export type Group = { mesh: TerraProgrammaticMesh; material: TerraPbrMaterialOptions; nodes: Node[] };
export type Spectrum = { bins: Uint8Array; binHz: number };
export type SceneAction = {
  label: string;
  status: string;
  disabled: boolean;
  run(): void;
  aim?(ray: WorldRay): number | undefined;
};
export type Scene = {
  groups: Group[];
  distance: number;
  pitch: number;
  yaw: number;
  orbit?: { minPitch: number; minZoom: number; maxZoom: number; maxPortraitScale: number };
  lights: [direction: Vec3, irradiance: Vec3][];
  extraLights?: TerraStaticGlbRendererDirectLight[];
  center?: Vec3;
  sky?: { fragment: string; value(): number };
  camera?(seconds: number): { yaw: number; pitch: number; zoom: number; roll?: number; center?: Vec3 };
  update(seconds: number, spectrum?: Spectrum): void;
  control?: { label: string; initial: number; set(value: number): void };
  action?: SceneAction;
  reset?(): void;
  dispose?(): void;
  lod?: boolean;
  bloom?: TerraStaticGlbRendererOptions['hdrBloom'];
  sun?: TerraStaticGlbRendererDirectFrameOptions['directionalShadow'];
  gpu?: {
    count: number;
    attach(renderer: TerraStaticGlbRenderer): Promise<{ draw(seconds: number, eye: Vec3): void; dispose(): void }>;
  };
};

export async function mount(canvas: HTMLCanvasElement, scene: Scene, model?: ArrayBuffer) {
  const capacity = scene.groups.reduce((sum, group) => sum + group.nodes.length, scene.gpu?.count ?? 0);
  // HDR targets must keep a stable backing size until prepareHdrTarget has finished.
  function sizeChanged() {
    if (!scene.bloom) return false;
    const scale = Math.min(devicePixelRatio, 2048 / Math.max(1, canvas.clientWidth, canvas.clientHeight));
    const width = Math.max(1, Math.floor(canvas.clientWidth * scale));
    const height = Math.max(1, Math.floor(canvas.clientHeight * scale));
    if (canvas.width === width && canvas.height === height) return false;
    canvas.width = width;
    canvas.height = height;
    return true;
  }
  sizeChanged();
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    canvasSizing: scene.bloom ? 'backing-store' : 'css-pixels', directLighting: 'bounded',
    ...(scene.bloom && { outputColor: 'hdr-reinhard', hdrBloom: scene.bloom }),
    ...(scene.sun && { directionalShadow: { mapSize: 1024, comparisonFilter: 'linear' } }),
    maxDrawCount: model ? undefined : capacity,
    mixedScene: model ? undefined : {
      drawCapacity: capacity, instancing: true,
      ...(scene.lod && { gpuFrustumCulling: true, gpuLod: { pixelTolerance: 2 } }),
    },
  });
  const groups: Awaited<ReturnType<typeof attachRigidGroup>>[] = [];
  let gpu: Awaited<ReturnType<NonNullable<Scene['gpu']>['attach']>> | undefined;
  let sky: Awaited<ReturnType<typeof atmosphere>> | undefined;
  async function dispose() {
    try {
      gpu?.dispose();
      await sky?.draw.dispose();
      for (const group of groups) await group.dispose();
    } finally {
      await renderer.dispose();
    }
  }

  try {
    let center: Vec3 = scene.center ?? [0, 0, 0], baseDistance = scene.distance;
    if (model) {
      await renderer.setScene(model);
      const fit = terraFitCameraBounds(renderer.getSceneWorldBounds());
      if (!fit) throw new Error('Empty GLB scene');
      center = fit.center;
      baseDistance = 2.7 * fit.radius;
    } else {
      scene.update(0);
      if (scene.sky && scene.bloom) sky = await atmosphere(renderer.device, scene.sky.fragment);
      gpu = await scene.gpu?.attach(renderer);
      for (const [i, { mesh, material, nodes }] of scene.groups.entries()) {
        groups.push(await attachRigidGroup(renderer, 'group-' + i, mesh, material, nodes));
      }
    }
    const directLights: TerraStaticGlbRendererDirectLight[] = scene.lights.map(([directionToLight, irradiance]) => ({
      kind: 'directional' as const, light: { directionToLight, irradiance },
    }));
    if (scene.extraLights) directLights.push(...scene.extraLights);
    let clip: Float32Array | undefined;
    return {
      aim(x: number, y: number) {
        if (!clip || !scene.action?.aim || scene.action.disabled) return;
        const viewport = canvas.getBoundingClientRect();
        if (x < viewport.left || x >= viewport.right || y < viewport.top || y >= viewport.bottom) return;
        return scene.action.aim(createCursorWorldRay({
          cursor: [x, y], viewport, inverseViewProjection: invertWebGpuViewProjection(clip),
        }));
      },
      resize() {
        if (sizeChanged()) return renderer.prepareHdrTarget();
      },
      draw(seconds: number, yaw: number, pitch: number, zoom: number, spectrum?: Spectrum) {
        if (!model) scene.update(seconds, spectrum);
        const aspect = Math.max(1, canvas.clientWidth) / Math.max(1, canvas.clientHeight);
        const fit = Math.max(1, 1 / (aspect * 0.88));
        const distance = baseDistance * zoom * Math.min(fit, scene.orbit?.maxPortraitScale ?? Infinity);
        const angle = model ? yaw + seconds * 0.2 : yaw;
        const offset = scene.camera?.(seconds);
        const view = terraOrbitPerspectiveFrame(offset?.center ?? center, baseDistance, angle + (offset?.yaw ?? 0),
          Math.min(1.56, Math.max(-1.56, pitch + (offset?.pitch ?? 0))), distance * (offset?.zoom ?? 1), aspect, 0.86);
        if (offset?.roll) bank(view, offset.roll);
        gpu?.draw(seconds, view.eye);
        sky?.update(view, seconds, scene.sky!.value());
        renderer.render({ viewProjectionMatrix: view.clip, cameraPosition: view.eye }, {
          directLights, directionalShadow: scene.sun, terrain: sky?.draw,
        });
        clip = view.clip;
      },
      get diagnostics() { return renderer.lastFrameDiagnostics; },
      dispose,
    };
  } catch (error) {
    await dispose();
    throw error;
  }
}
