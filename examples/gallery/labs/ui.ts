import type { Step } from './common.ts';

export interface View {
  canvas: HTMLCanvasElement;
  overlay: HTMLElement;
  range(label: string, min: number, max: number, initial: number, step?: number): HTMLInputElement;
  choice(label: string, options: readonly string[]): HTMLSelectElement;
  button(label: string, onClick: (button: HTMLButtonElement) => void): HTMLButtonElement;
  output(): HTMLOutputElement;
  hint(message: string, credit?: { text: string; href: string }): void;
  status(message: string): void;
  progress(label: string, fraction?: number): void;
  run(draw: Step, dispose?: () => void): void;
}
