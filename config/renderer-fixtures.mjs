/** The same HTML entries are exercised by the release check and built by Vite. */
export const rendererFixtures = [
  { id: 'lighting', path: 'tests/browser/terra-pbr-test.html', result: '#status' },
  { id: 'normals', path: 'tests/browser/terra-normal-gpu-test.html', result: '#status' },
  { id: 'ibl', path: 'tests/browser/terra-viewer-diffuse-ibl-test.html' },
  { id: 'shadows', path: 'tests/terra-directional-shadow-lifecycle-browser.html' },
  { id: 'bloom', path: 'tests/terra-bloom-gpu.browser.html' },
  { id: 'picking', path: 'tests/browser/terra-viewer-picking-test.html', result: '#pick-status' },
  { id: 'node-poses', path: 'tests/terra-node-poses.browser.html' },
  { id: 'lod', path: 'tests/terra-instance-position-lod-gpu.browser.html' },
  { id: 'scene-lod', path: 'tests/terra-public-programmatic-lod.browser.html', trigger: '#run' },
  { id: 'glb-lod', path: 'tests/terra-viewer-instance-lod-gpu-selector.browser.html' },
  { id: 'hdr', path: 'tests/terra-public-hdr-exposure.browser.html', trigger: '#run' },
];
