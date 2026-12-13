import type { Module } from '../runtime/types.ts';

export interface KeyboardTransitions {
  readonly pressed: ReadonlySet<string>;
  readonly released: ReadonlySet<string>;
}

function empty() { return { pressed: new Set<string>(), released: new Set<string>() }; }

/** Per-app keyboard state. DOM subscriptions exist only while its module is installed. */
export function createKeyboardInput(target: EventTarget, id = 'keyboard') {
  const down = new Set<string>();
  let installed = false;
  let pending = empty(), visual = empty(), fixed = empty();
  const keydown = (event: Event) => {
    const code = (event as KeyboardEvent).code;
    if (code && !down.has(code)) { down.add(code); pending.pressed.add(code); }
  };
  const keyup = (event: Event) => {
    const code = (event as KeyboardEvent).code;
    if (down.delete(code)) pending.released.add(code);
  };
  const blur = () => {
    for (const code of down) pending.released.add(code);
    down.clear();
  };
  const module: Module = {
    id,
    install({ scope, system }) {
      if (installed) throw new Error('Keyboard input is already installed');
      installed = true;
      scope.own(() => { installed = false; down.clear(); pending = empty(); visual = empty(); fixed = empty(); }, reset => reset());
      const listen = (type: string, listener: EventListener) => {
        target.addEventListener(type, listener);
        scope.own(() => target.removeEventListener(type, listener), unsubscribe => unsubscribe());
      };
      listen('keydown', keydown);
      listen('keyup', keyup);
      listen('blur', blur);
      system({ id: 'collect', phase: 'collect', run(frame) {
        visual = pending;
        pending = empty();
        if (frame.simulationPaused) fixed = empty();
        else {
          for (const code of visual.pressed) fixed.pressed.add(code);
          for (const code of visual.released) fixed.released.add(code);
        }
        return undefined;
      } });
      return undefined;
    },
  };
  return {
    module,
    isDown: (code: string) => down.has(code),
    axis: (negative: string, positive: string) => Number(down.has(positive)) - Number(down.has(negative)),
    frameTransitions: (): KeyboardTransitions => visual,
    consumeFixed: (): KeyboardTransitions => {
      const snapshot = fixed;
      fixed = empty();
      return snapshot;
    },
  };
}
