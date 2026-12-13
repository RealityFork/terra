// Write the deterministic generated two-target weights-animation fixture as a public GLB.
import { writeFile } from 'node:fs/promises';
import { buildMorphAnimationDemoGLB } from '../tests/support/terra/fixtures/gltf-morph-demo.ts';

const glb = buildMorphAnimationDemoGLB();
await writeFile(new URL('../tests/fixtures/public/terra-test-morph-animation.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test-morph-animation.glb (' + glb.byteLength + ' bytes)');
