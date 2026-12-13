import { generateLandscape } from './caldera-landscape';

const landscape = generateLandscape();
const { mesh, lava, basalt, dusk } = landscape;

// Give the renderer ownership of the array buffers. The worker no longer needs them.
self.postMessage(landscape, {
  transfer: [
    mesh.positions.buffer, mesh.normals.buffer, mesh.indices.buffer, mesh.texcoords.buffer,
    basalt.pixels.buffer, lava.pixels.buffer, dusk.pixels.buffer,
  ],
});
