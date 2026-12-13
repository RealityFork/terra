export interface ViewerNetworkSample {
  readonly button: EventTarget | null;
  readonly url: string;
  readonly filename: string;
  readonly loadingText: string;
  readonly errorPrefix: string;
}
export interface ViewerNetworkSamplesContext {
  readonly samples: readonly ViewerNetworkSample[];
  nextRequest(): number;
  isCurrentRequest(id: number): boolean;
  clearCurrentModel(): void;
  setStatus(message: string, state?: 'error'): void;
  loadGLB(file: File, requestId: number): Promise<void>;
  fetch(url: string): Promise<Pick<Response, 'ok' | 'status' | 'arrayBuffer'>>;
}

/** Binds network sample requests and suppresses responses superseded by a newer load. */
export function bindViewerNetworkSamples(context: ViewerNetworkSamplesContext): () => void {
  const handlers: Array<readonly [EventTarget, EventListener]> = [];
  let disposed = false;
  for (const sample of context.samples) {
    if (!sample.button) continue;
    const handler: EventListener = () => {
      const requestId = context.nextRequest();
      context.clearCurrentModel();
      context.setStatus(sample.loadingText);
      void (async () => {
        try {
          const response = await context.fetch(sample.url);
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          const bytes = await response.arrayBuffer();
          if (disposed || !context.isCurrentRequest(requestId)) return;
          await context.loadGLB(new File([bytes], sample.filename, { type: 'model/gltf-binary' }), requestId);
        } catch (error) {
          if (!disposed && context.isCurrentRequest(requestId)) {
            context.setStatus(sample.errorPrefix + (error instanceof Error ? error.message : String(error)), 'error');
          }
        }
      })();
    };
    sample.button.addEventListener('click', handler);
    handlers.push([sample.button, handler]);
  }
  return () => {
    if (disposed) return;
    disposed = true;
    for (const [button, handler] of handlers) button.removeEventListener('click', handler);
    handlers.length = 0;
  };
}
