import { preview, type Card } from './cards';

export function sceneNavigation(scope: (entry: Card) => Card[], choose: (entry: Card) => void) {
  const previous = document.querySelector<HTMLButtonElement>('#previous')!;
  const next = document.querySelector<HTMLButtonElement>('#next-scene')!;
  const standalone = document.querySelector<HTMLAnchorElement>('#standalone')!;
  let sequence: Card[] = [];
  let index = 0;
  function neighbor(delta: number) {
    return sequence[(index + delta + sequence.length) % sequence.length];
  }
  function step(delta: number) {
    if (sequence.length > 1) choose(neighbor(delta));
  }
  const controls = document.querySelector<HTMLElement>('.scene-nav')!;
  controls.onkeydown = event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.repeat) return;
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      step(event.key === 'ArrowLeft' ? -1 : 1);
    }
  };
  previous.onclick = () => step(-1);
  next.onclick = () => step(1);
  function update(entry: Card) {
    sequence = scope(entry);
    index = sequence.indexOf(entry);
    document.getElementById('name')!.textContent = entry.title;
    document.getElementById('detail')!.textContent = entry.detail;
    document.getElementById('scope')!.textContent = entry.category;
    document.getElementById('position')!.textContent = (index + 1) + ' / ' + sequence.length;
    standalone.hidden = !('page' in entry);
    if ('page' in entry) standalone.href = entry.page;
    for (const button of [previous, next]) {
      const before = button === previous;
      const scene = neighbor(before ? -1 : 1);
      button.disabled = sequence.length < 2;
      button.title = button.disabled ? 'Only matching scene' : (before ? '← ' : '') + scene.title + (before ? '' : ' →');
      preview(button.querySelector('img')!, scene.id);
    }
  }
  return { update, step };
}

// Keep each lab's canvas, input handlers and GPU lifetime in its own document.
// A fresh frame per route avoids accumulating nested browser history entries.
export function openExhibit(host: HTMLElement, entry: Extract<Card, { page: string }>,
  shortcut: (event: KeyboardEvent) => void, escape: () => void, back: () => void) {
  const frame = document.createElement('iframe');
  frame.id = 'exhibit';
  frame.title = entry.title;
  frame.src = entry.page;
  frame.onload = () => {
    const doc = frame.contentDocument;
    if (!doc) return;
    // The parent toolbar already offers Gallery and View code.
    doc.querySelectorAll('[data-standalone]').forEach(node => node.remove());
    // Returning from a standalone scene must not nest a second gallery.
    if (doc.querySelector('#catalog') && doc.querySelector('#player')) {
      frame.remove();
      back();
      return;
    }
    doc.addEventListener('keydown', event => {
      if (event.key === 'Escape' && !event.repeat) {
        event.preventDefault();
        event.stopImmediatePropagation();
        escape();
      } else {
        shortcut(event);
        if (event.defaultPrevented) event.stopImmediatePropagation();
      }
    }, true);
  };
  host.append(frame);
  return frame;
}
