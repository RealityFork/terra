export const phases = ['collect', 'fixed', 'frame', 'extract', 'render', 'retire'] as const;
export type Phase = typeof phases[number];

declare const moduleHandle: unique symbol;
declare const systemRef: unique symbol;
export type ModuleHandle = { readonly [moduleHandle]: never };
export type SystemRef = { readonly [systemRef]: never };

export interface FrameContext {
  readonly frameIndex: number;
  readonly tickIndex: number;
  readonly frameDt: number;
  readonly fixedDt: number;
  readonly simulationTime: number;
  readonly alpha: number;
  readonly simulationPaused: boolean;
}

export interface SystemDefinition {
  readonly id: string;
  readonly phase: Phase;
  readonly before?: readonly SystemRef[];
  readonly after?: readonly SystemRef[];
  run(frame: FrameContext): undefined;
}

export interface ModuleContext {
  readonly scope: Scope;
  system(definition: SystemDefinition): SystemRef;
}

export interface Module {
  readonly id: string;
  readonly requires?: readonly ModuleHandle[];
  install(context: ModuleContext): undefined;
}

export interface TaskDefinition<T> {
  readonly key?: string;
  run(signal: AbortSignal): Promise<T>;
  apply(result: T): undefined;
  release(result: T): void;
  onError?(error: unknown): undefined;
}

export interface TaskHandle {
  readonly signal: AbortSignal;
  cancel(): void;
}

export interface Scope {
  readonly id: string;
  readonly signal: AbortSignal;
  readonly closed: boolean;
  child(name: string): Scope;
  own<T>(value: T, release: (value: T) => void): T;
  task<T>(definition: TaskDefinition<T>): TaskHandle;
  inspectResources(): Readonly<{ owned: number; tasks: number; children: number }>;
  dispose(): void;
}

export interface EventChannel<T> {
  publish(event: T): void;
  subscribe(scope: Scope, callback: (event: T, frame: FrameContext) => undefined): () => void;
}

export type AppState = 'stopped' | 'running' | 'disposed';

export interface FrameDriver {
  /** Schedule a future frame, passing a monotonic timestamp in milliseconds. */
  request(callback: (timestampMs: number) => void): number;
  cancel(id: number): void;
}

export type RuntimeErrorCode =
  | 'state' | 'scope' | 'ownership' | 'duplicate' | 'dependency' | 'system-order'
  | 'synchronous-contract' | 'time' | 'install' | 'system' | 'task' | 'callback' | 'cleanup';

export interface RuntimeLocation {
  readonly scopeId?: string;
  readonly moduleId?: string;
  readonly systemId?: string;
  readonly phase?: Phase;
}

export class RuntimeError extends Error {
  constructor(readonly code: RuntimeErrorCode, message: string, readonly location: RuntimeLocation = {}, cause?: unknown) {
    super(message, { cause });
    this.name = 'TerraRuntimeError';
  }
}

export interface AppOptions {
  readonly fixedStep?: number;
  readonly maxFrameDt?: number;
  readonly maxSubSteps?: number;
  readonly driver?: FrameDriver;
  readonly onError?: (error: RuntimeError) => void;
}

export interface App {
  readonly root: Scope;
  readonly state: AppState;
  readonly discardedSimulationTime: number;
  use(module: Module, options?: { scope?: Scope }): ModuleHandle;
  remove(handle: ModuleHandle): void;
  start(): void;
  stop(): void;
  step(frameDeltaSeconds: number): void;
  setSimulationPaused(paused: boolean): void;
  defer(target: Scope, operation: () => undefined): void;
  command(target: Scope, operation: () => undefined): void;
  channel<T>(target: Scope, phase: Phase): EventChannel<T>;
  inspectSchedule(): Readonly<Record<Phase, readonly (RuntimeLocation & { readonly ref: SystemRef })[]>>;
  inspectModules(): readonly { readonly id: string; readonly handle: ModuleHandle; readonly scopeId: string;
    readonly requires: readonly ModuleHandle[] }[];
  dispose(): void;
}
