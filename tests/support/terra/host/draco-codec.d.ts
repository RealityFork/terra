declare module 'draco3dgltf/draco_decoder_gltf_nodejs.js' {
  const createDracoDecoderModule: (options: {readonly wasmBinary: ArrayBuffer}) =>
    Promise<import('../../../../src/terra/gltf/gltf-draco-codec.ts').TerraDracoModule>;
  export default createDracoDecoderModule;
}

declare module 'draco3dgltf/draco_decoder_gltf.wasm?url' {
  const url: string;
  export default url;
}
