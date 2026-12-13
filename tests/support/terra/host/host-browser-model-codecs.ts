import { decodeTerraDracoGlb, type TerraDracoDecoder } from '../../../../src/terra/gltf/gltf-draco.ts';
import { createTerraDracoDecoder } from '../../../../src/terra/gltf/gltf-draco-codec.ts';
import { decodeTerraMeshoptGlb } from '../../../../src/terra/gltf/gltf-meshopt.ts';
import { createTerraBasisTranscoder, type TerraBasisModule } from '../../../../src/terra/materials/basis-transcoder.ts';
import { Ktx2TextureError, type BasisTextureTranscoder } from '../../../../src/terra/materials/ktx2.ts';

let pendingDraco: Promise<TerraDracoDecoder> | undefined;
let pendingBasis: Promise<BasisTextureTranscoder> | undefined;

function requestDraco(): Promise<TerraDracoDecoder> {
  return pendingDraco ??= (async () => {
    const [{default:initialize},{default:wasmUrl}] = await Promise.all([
      import('draco3dgltf/draco_decoder_gltf_nodejs.js'),
      import('draco3dgltf/draco_decoder_gltf.wasm?url'),
    ]);
    const response = await fetch(wasmUrl);
    if (!response.ok) throw new Error('Could not load the standalone Draco decoder: HTTP '+response.status);
    return createTerraDracoDecoder(await initialize({wasmBinary:await response.arrayBuffer()}));
  })().catch(error=>{ pendingDraco=undefined;throw error; });
}

type InitializeBasis = (options: { readonly wasmBinary: ArrayBuffer }) => Promise<TerraBasisModule>;

function loadBasisScript(url: string): Promise<InitializeBasis> {
  // The standalone Emscripten build exposes its factory from a classic script.
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = url;
    script.onload = () => {
      script.remove();
      const initialize = (window as Window & { BASIS?: InitializeBasis }).BASIS;
      if (typeof initialize === 'function') resolve(initialize);
      else reject(new Error('Basis Universal script did not provide its factory'));
    };
    script.onerror = () => {
      script.remove();
      reject(new Error('Could not load the Basis Universal script'));
    };
    document.head.append(script);
  });
}

function requestBasis(): Promise<BasisTextureTranscoder> {
  return pendingBasis ??= (async () => {
    // Import only the Binomial codec assets from the installed package.
    const [{ default: scriptUrl }, { default: wasmUrl }] = await Promise.all([
      import('three/examples/jsm/libs/basis/basis_transcoder.js?url'),
      import('three/examples/jsm/libs/basis/basis_transcoder.wasm?url'),
    ]);
    const response = await fetch(wasmUrl);
    if (!response.ok) throw new Error('Could not load the standalone Basis transcoder: HTTP ' + response.status);
    const [initialize, wasmBinary] = await Promise.all([loadBasisScript(scriptUrl), response.arrayBuffer()]);
    return createTerraBasisTranscoder(await initialize({ wasmBinary }));
  })().catch(error => {
    pendingBasis = undefined;
    throw new Ktx2TextureError('KTX2 could not initialize Basis Universal', { cause: error });
  });
}

const browserBasisTranscoder: BasisTextureTranscoder = async (source, target, mipCount) => {
  const transcode = await requestBasis();
  return transcode(source, target, mipCount);
};

export const browserModelCodecs = {
  meshoptDecoder: async ()=>(await import('meshoptimizer/decoder')).MeshoptDecoder,
  dracoDecoder: requestDraco,
  basisTranscoder: browserBasisTranscoder,
} as const;

export async function normalizeBrowserGlb(bytes: Uint8Array<ArrayBuffer>, maxBytes: number): Promise<Uint8Array<ArrayBuffer>> {
  const expanded = await decodeTerraMeshoptGlb(bytes,browserModelCodecs.meshoptDecoder,maxBytes);
  return decodeTerraDracoGlb(expanded,browserModelCodecs.dracoDecoder,maxBytes);
}
