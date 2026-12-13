export class TerraStaticGlbRendererError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraStaticGlbRendererError';
  }
}

export function failStaticRenderer(message: string): never {
  throw new TerraStaticGlbRendererError(message);
}
