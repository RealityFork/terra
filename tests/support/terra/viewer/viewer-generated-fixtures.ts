import { buildMorphAnimationDemoGLB } from '../fixtures/gltf-morph-demo.ts';
import { buildMorphColorAnimationDemoGLB } from '../fixtures/gltf-morph-color-demo.ts';
import { createViewerSkinningGlbFixture } from '../fixtures/viewer-skinning-glb-fixture.ts';
import { createViewerSkinningShowcaseGlbFixture } from '../fixtures/viewer-skinning-showcase-fixture.ts';
import { createViewerSkinningColorGlbFixture } from '../fixtures/viewer-skinning-color-fixture.ts';
import { buildPntNormalMapGlbSample } from '../fixtures/viewer-skinning-pnt-normal-map-fixture.ts';
import { buildMorphSkinPntAnimatedGlb } from '../fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { buildViewerTextureTransformFixtureGlb } from '../fixtures/viewer-texture-transform-fixture.ts';
import { buildTerraPunctualLightAnimatedDemoGlb, buildTerraPunctualLightDemoGlb } from '../fixtures/gltf-punctual-light-demo-fixture.ts';
import { buildViewerEmissiveStrengthFixtureGlb } from '../fixtures/viewer-emissive-strength-fixture.ts';
import { buildViewerPbrTextureUvFixtureGlb } from '../fixtures/viewer-pbr-texture-uv-fixture.ts';
import { buildViewerNormalOcclusionTextureUvFixtureGlb } from '../fixtures/viewer-normal-occlusion-texture-uv-fixture.ts';
import { createViewerAttributeAwareLodFixtureGlb } from '../fixtures/viewer-attribute-aware-lod-fixture.ts';
import { buildViewerAlphaPickingFixtureGlb } from '../fixtures/viewer-alpha-picking-fixture.ts';

export interface ViewerGeneratedFixturesContext {
  buttons: {
    textureTransform: EventTarget; pbrTextureTransform: EventTarget; pbrUv1: EventTarget;
    normalOcclusionUv: EventTarget; alphaPicking: EventTarget; attributeAwareLod: EventTarget;
    skinning: EventTarget; skinningShowcase: EventTarget; skinningColor: EventTarget;
    skinningPnt: EventTarget; morphSkinPnt: EventTarget; morph: EventTarget; morphColor: EventTarget;
    punctual: EventTarget | null; animatedPunctual: EventTarget | null; emissiveStrength: EventTarget | null;
  };
  toggles: {
    textureTransform: HTMLInputElement; pbrUv1: HTMLInputElement; normalOcclusionUv: HTMLInputElement;
    alphaPicking: HTMLInputElement; skinning: HTMLInputElement; morph: HTMLInputElement;
  };
  skinningStatus: HTMLElement;
  morphStatus: HTMLElement;
  invalidatePicking(): void;
  nextRequest(): number;
  isCurrentRequest(id: number): boolean;
  clearCurrentModel(): void;
  setStatus(message: string, state?: 'error'): void;
  loadGLB(file: File, requestId?: number): Promise<void>;
}

type Fixture = {
  button: EventTarget | null;
  build(): Uint8Array;
  filename: string;
  prepare?(): void;
  explicitRequest?: boolean;
  onBuildError?(error: unknown): void;
};
const errorText = (error: unknown) => error instanceof Error ? error.message : String(error);

export function bindViewerGeneratedFixtures(context: ViewerGeneratedFixturesContext): () => void {
  const { buttons: b, toggles: t } = context;
  const handlers: Array<[EventTarget, EventListener]> = [];
  const file = (bytes: Uint8Array, name: string) => {
    const owned = new Uint8Array(bytes.byteLength);
    owned.set(bytes);
    return new File([owned.buffer], name, { type: 'model/gltf-binary' });
  };
  const statusError = (prefix: string, target?: HTMLElement, second?: HTMLElement) => (error: unknown) => {
    const message = prefix + errorText(error);
    if (target) target.textContent = message;
    if (second) second.textContent = message;
    context.setStatus(message, 'error');
  };
  const fixtures: Fixture[] = [
    { button: b.textureTransform, build: buildViewerTextureTransformFixtureGlb, filename: 'terra-texture-transform-fixture.glb', prepare: () => { t.textureTransform.checked = true; }, explicitRequest: true },
    { button: b.pbrTextureTransform, build: buildViewerPbrTextureUvFixtureGlb, filename: 'terra-pbr-texture-transform-fixture.glb', prepare: () => { t.textureTransform.checked = true; t.pbrUv1.checked = false; }, explicitRequest: true },
    { button: b.pbrUv1, build: () => buildViewerPbrTextureUvFixtureGlb({ metallicRoughnessTexCoord: 1 }), filename: 'terra-pbr-uv1-fixture.glb', prepare: () => { t.pbrUv1.checked = true; t.textureTransform.checked = false; }, explicitRequest: true },
    { button: b.normalOcclusionUv, build: buildViewerNormalOcclusionTextureUvFixtureGlb, filename: 'terra-normal-occlusion-uv-fixture.glb', prepare: () => { t.normalOcclusionUv.checked = true; t.pbrUv1.checked = false; t.textureTransform.checked = true; }, explicitRequest: true },
    { button: b.alphaPicking, build: buildViewerAlphaPickingFixtureGlb, filename: 'terra-alpha-aware-picking.glb', prepare: () => { t.alphaPicking.checked = true; context.invalidatePicking(); t.textureTransform.checked = true; } },
    { button: b.attributeAwareLod, build: createViewerAttributeAwareLodFixtureGlb, filename: 'terra-attribute-aware-lod-fixture.glb', onBuildError: statusError('Could not build attribute-aware LOD fixture: ') },
    { button: b.skinning, build: createViewerSkinningGlbFixture, filename: 'terra-viewer-skinning-fixture.glb', prepare: () => { t.skinning.checked = true; } },
    { button: b.skinningShowcase, build: createViewerSkinningShowcaseGlbFixture, filename: 'terra-viewer-skinning-showcase.glb', prepare: () => { t.skinning.checked = true; } },
    { button: b.skinningColor, build: createViewerSkinningColorGlbFixture, filename: 'terra-viewer-skinning-color-fixture.glb', prepare: () => { t.skinning.checked = true; } },
    { button: b.skinningPnt, build: buildPntNormalMapGlbSample, filename: 'terra-viewer-skinning-pnt-normal-map.glb', prepare: () => { t.skinning.checked = true; }, onBuildError: statusError('Could not build PNT normal-map fixture: ', context.skinningStatus) },
    { button: b.morphSkinPnt, build: () => buildMorphSkinPntAnimatedGlb({ normalMap: true }), filename: 'terra-morph-skin-pnt-normal-map-animation.glb', prepare: () => { t.skinning.checked = true; t.morph.checked = true; }, onBuildError: statusError('Could not build morph+skin P/N/T fixture: ', context.skinningStatus, context.morphStatus) },
    { button: b.morph, build: buildMorphAnimationDemoGLB, filename: 'terra-gpu-morph-animation-fixture.glb', prepare: () => { t.morph.checked = true; }, onBuildError: statusError('Could not build morph fixture: ', context.morphStatus) },
    { button: b.morphColor, build: buildMorphColorAnimationDemoGLB, filename: 'terra-gpu-morph-color-animation-fixture.glb', prepare: () => { t.morph.checked = true; }, onBuildError: statusError('Could not build morph COLOR_0 fixture: ', context.morphStatus) },
  ];
  for (const fixture of fixtures) {
    if (!fixture.button) continue;
    const handler: EventListener = () => {
      fixture.prepare?.();
      try {
        const bytes = fixture.build();
        const request = fixture.explicitRequest ? context.nextRequest() : undefined;
        void context.loadGLB(file(bytes, fixture.filename), request);
      } catch (error) {
        if (fixture.onBuildError) fixture.onBuildError(error);
        else throw error;
      }
    };
    fixture.button.addEventListener('click', handler);
    handlers.push([fixture.button, handler]);
  }
  const bindPunctual = (button: EventTarget | null, build: () => Uint8Array, filename: string) => {
    if (!button) return;
    const handler: EventListener = () => {
      const request = context.nextRequest();
      context.clearCurrentModel();
      context.setStatus(`Loading ${filename}…`);
      try { void context.loadGLB(file(build(), filename), request); }
      catch (error) {
        if (context.isCurrentRequest(request)) context.setStatus(`Could not build ${filename}: ${errorText(error)}`, 'error');
      }
    };
    button.addEventListener('click', handler); handlers.push([button, handler]);
  };
  bindPunctual(b.punctual, buildTerraPunctualLightDemoGlb, 'terra-punctual-lights-sample.glb');
  bindPunctual(b.animatedPunctual, buildTerraPunctualLightAnimatedDemoGlb, 'terra-animated-punctual-lights-sample.glb');
  if (b.emissiveStrength) {
    const button = b.emissiveStrength;
    const handler: EventListener = () => {
      const request = context.nextRequest();
      context.clearCurrentModel();
      context.setStatus('Loading KHR_materials_emissive_strength sample…');
      void context.loadGLB(file(buildViewerEmissiveStrengthFixtureGlb(), 'terra-emissive-strength-sample.glb'), request)
        .catch(error => { if (context.isCurrentRequest(request)) context.setStatus(`Could not load emissive-strength sample: ${errorText(error)}`, 'error'); });
    };
    button.addEventListener('click', handler); handlers.push([button, handler]);
  }
  return () => { for (const [button, handler] of handlers) button.removeEventListener('click', handler); handlers.length = 0; };
}
