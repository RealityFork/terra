import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';

/** Shared test/browser wrapper around the exact production viewer demo GLB bytes. */
export function buildSharedAttributeAwareLodGlb(): Uint8Array {
  return createViewerAttributeAwareLodFixtureGlb();
}
