import { Node, createTerraPbrMaterial, createTerraStaticGlbRenderer } from '@realityfork/terra/render';

type Mesh = { positions: Float32Array; normals: Float32Array; indices: Uint16Array };
type Chunk = { matrices: Float32Array };
type Orb = { position: [number, number, number]; rgb: [number, number, number]; intensity: number; lane: number };
type Inputs = {
  NEAR: number;
  FAR: number;
  viewProjection(eye: Float32Array, target: Float32Array, aspect: number): Float32Array;
  makeOrbGeometry(): { positions: Float32Array; indices: Uint16Array };
};
const linear = (v: number) => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
function rgb(values: number[], scale = 1): [number, number, number] {
  return [linear(values[0]) * scale, linear(values[1]) * scale, linear(values[2]) * scale];
}
const matrixAt = (x: number, y: number, z: number) => new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);

export async function createPublicTerra(canvas: HTMLCanvasElement, mesh: Mesh, chunks: Chunk[], inputs: Inputs) {
  const renderer = await createTerraStaticGlbRenderer(canvas, { directLighting: 'bounded', outputColor: 'hdr-reinhard', canvasSizing: 'backing-store',
    hdrDistanceFog: { near: inputs.NEAR, far: inputs.FAR, density: .006, colorLinear: rgb([2/255,3/255,8/255]) },
    // Wide displays can see more than 65 chunks of 1,000 knots simultaneously.
    mixedScene: { drawCapacity: 100_000, instancing: true, gpuFrustumCulling: true, gpuLod: { pixelTolerance: 2 } } });
  type Asset = Awaited<ReturnType<typeof renderer.loadSceneAsset>>;
  type Handle = ReturnType<typeof renderer.applySceneInstanceChanges>[number];
  const active = new Map<number, readonly Handle[]>();
  let orbHandles: readonly Handle[] = [];
  let generation = 0;
  async function asset(id: string, geometry: Mesh, material: ReturnType<typeof createTerraPbrMaterial>) {
    const node = new Node(id);
    return renderer.loadSceneAsset(id, { kind: 'programmatic', scene: { roots: [node], lights: [],
      meshes: [{ positions: geometry.positions, normals: geometry.normals, indices: Uint32Array.from(geometry.indices) }], materials: [material],
      meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }] } });
  }
  try {
    const relic = await asset('relic', mesh, createTerraPbrMaterial({ baseColorFactor: [...rgb([102/255,149/255,162/255]),1],
      metallicFactor: .15, roughnessFactor: .62, doubleSided: true }));
    const sphere = inputs.makeOrbGeometry();
    const ball = { positions: Float32Array.from(sphere.positions, v => v * .55), normals: sphere.positions, indices: sphere.indices };
    const orbAssets: Asset[] = [];
    for (const [i, color] of [[80/255,220/255,1],[1,105/255,180/255],[1,196/255,90/255]].entries()) {
      orbAssets.push(await asset('orb-'+i, ball, createTerraPbrMaterial({ baseColorFactor: [0,0,0,1], emissiveFactor: rgb(color) })));
    }
    const sh = new Float32Array(27);
    sh.set(rgb([172/255,207/255,1], .09 / 0.282095));
    await renderer.setDiffuseEnvironmentSH(sh);
    function placeChunks(visible: number[]) {
      const wanted = new Set(visible);
      const spare: (readonly Handle[])[] = [];
      for (const [id, handles] of active) {
        if (!wanted.has(id)) { spare.push(handles); active.delete(id); }
      }
      const creates = [], updates = [], added: number[] = [];
      for (const id of visible) {
        if (active.has(id)) continue;
        const matrices = chunks[id].matrices;
        const handles = spare.pop();
        if (handles) active.set(id, handles); else added.push(id);
        for (let i = 0; i < matrices.length / 16; i++) {
          const worldMatrix = matrices.subarray(i * 16, i * 16 + 16);
          if (handles) updates.push({ handle: handles[i], worldMatrix });
          else creates.push({ id: 'r' + (++generation), asset: relic, worldMatrix });
        }
      }
      if (!creates.length && !updates.length && !spare.length) return;
      const created = renderer.applySceneInstanceChanges({ creates, updates, removes: spare.flat() });
      let offset = 0;
      for (const id of added) {
        const length = chunks[id].matrices.length / 16;
        active.set(id, created.slice(offset, offset + length)); offset += length;
      }
    }
    return {
      async render(camera: { eye: Float32Array; target: Float32Array }, visible: number[], width: number, height: number, orbs: Orb[] = []) {
        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width;
          canvas.height = height;
          await renderer.prepareHdrTarget();
        }
        placeChunks(visible);
        const common = Math.min(orbHandles.length, orbs.length);
        const additions = renderer.applySceneInstanceChanges({
          creates: orbs.slice(common).map((o,i) => ({ id: 'orb'+(common+i), asset: orbAssets[o.lane], worldMatrix: matrixAt(...o.position) })),
          updates: orbs.slice(0,common).map((o,i) => ({ handle: orbHandles[i], worldMatrix: matrixAt(...o.position) })),
          removes: orbHandles.slice(common),
        });
        if (orbHandles.length !== orbs.length) orbHandles = [...orbHandles.slice(0,common), ...additions];
        const point = (position: number[], intensity: [number,number,number], range: number) => ({
          kind: 'point' as const, light: { position: position as [number,number,number], intensity, range } });
        renderer.render({ viewProjectionMatrix: inputs.viewProjection(camera.eye, camera.target, width/height),
          cameraPosition: [camera.eye[0], camera.eye[1], camera.eye[2]], backgroundColorLinear: rgb([2/255,3/255,8/255]) },
          { directLights: [point(Array.from(camera.eye), rgb([183/255,229/255,1],65),100),
            ...orbs.map(o => point(o.position, rgb(o.rgb,o.intensity),24))] });
      },
      diagnostics: () => renderer.lastFrameDiagnostics,
      dispose: () => renderer.dispose(),
    };
  } catch (error) { await renderer.dispose(); throw error; }
}
