import type { Card } from './cards';
import { guides, exhibitBrief } from './labs/guide';

// Only ship the application source and the recipes used by this gallery.
// Fetch a single file when selected, even in a browser without WebGPU.
const sources = import.meta.glob<string>([
  './*.ts',
  './labs/**/*.{ts,js,wgsl}',
  '../../docs/agent/code/rigid-group.ts',
  '../../docs/agent/code/frame-monitor.ts',
  '../../docs/agent/code/local-audio.ts',
], { query: '?raw', import: 'default' });
sources['./source.ts'] = () => import('./source.ts?raw').then(module => module.default);

// Keep the source as text. CSS counters add line numbers without affecting copy or selection.
function display(code: HTMLElement, text: string) {
  const tokens = /(\/\/.*|\/\*.*?\*\/)|('(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")|\b(import|export|from|type|const|let|var|function|return|for|of|if|else|new|await|async|try|catch|finally|throw|interface|switch|case|break|continue|fn|struct)\b|\b(\d+\.?\d*[uif]?)\b/g;
  const lines = document.createDocumentFragment();
  const rows = text.split('\n');
  for (const [i, row] of rows.entries()) {
    const line = document.createElement('span');
    line.className = 'line';
    let start = 0;
    for (const match of row.matchAll(tokens)) {
      line.append(row.slice(start, match.index));
      const token = document.createElement('span');
      token.className = match[1] ? 'comment' : match[2] ? 'string' : match[3] ? 'keyword' : 'number';
      token.textContent = match[0];
      line.append(token);
      start = match.index! + match[0].length;
    }
    line.append(row.slice(start));
    lines.append(line);
    if (i < rows.length - 1) lines.append('\n');
  }
  code.replaceChildren(lines);
}

export function sourceViewer(dialog: HTMLDialogElement) {
  const file = dialog.querySelector('select')!;
  const code = dialog.querySelector('code')!;
  const pre = dialog.querySelector('pre')!;
  const copy = dialog.querySelector<HTMLButtonElement>('#copy')!;
  const wrap = dialog.querySelector<HTMLButtonElement>('#wrap')!;
  const brief = dialog.querySelector<HTMLButtonElement>('#brief')!;
  const title = dialog.querySelector<HTMLElement>('#brief-title')!;
  let entry: Card;
  const location = dialog.querySelector<HTMLElement>('#file-path')!;
  let version = 0;
  function setWrap(value: boolean) {
    wrap.setAttribute('aria-pressed', String(value));
    pre.classList.toggle('wrapped', value);
  }
  setWrap(matchMedia('(max-width: 730px)').matches);
  wrap.onclick = () => setWrap(!pre.classList.contains('wrapped'));
  function showBrief(value: boolean) {
    brief.setAttribute('aria-pressed', String(value));
    brief.textContent = value ? 'View code' : 'Agent brief';
    dialog.setAttribute('aria-label', value ? 'Agent brief' : 'TypeScript source');
    file.hidden = wrap.hidden = value;
    title.hidden = !value;
    pre.classList.toggle('brief', value);
  }
  brief.onclick = async () => {
    if (pre.classList.contains('brief')) return changeFile();
    const ticket = ++version;
    showBrief(true);
    location.textContent = entry.title;
    copy.textContent = 'Copy';
    copy.disabled = true;
    code.textContent = 'Preparing brief…';
    try {
      const { agentBrief } = await import('./brief');
      if (ticket !== version) return;
      const text = 'page' in entry ? exhibitBrief(entry) : agentBrief(entry);
      code.replaceChildren();
      for (const [i, line] of text.split('\n').entries()) {
        if (i) code.append('\n');
        if (/^(Reference files in the Terra checkout|Look up the API|Acceptance check)$/.test(line)) {
          const heading = document.createElement('strong');
          heading.textContent = line;
          code.append(heading);
        } else if (line.startsWith('node ') || line.startsWith('- ')) {
          const item = document.createElement('span');
          item.className = 'command';
          item.textContent = line;
          code.append(item);
        } else code.append(line);
      }
      pre.scrollTo(0, 0);
      copy.disabled = false;
    } catch {
      if (ticket === version) code.textContent = 'Brief unavailable. Reopen this scene and try again.';
    }
  };
  async function changeFile() {
    showBrief(false);
    const path = file.value;
    const ticket = ++version;
    location.textContent = path.startsWith('../../') ? path.slice(6) : 'examples/gallery/' + path.slice(2);
    copy.textContent = 'Copy';
    copy.disabled = true;
    code.textContent = 'Loading source…';
    try {
      const text = await sources[path]();
      if (ticket !== version) return;
      display(code, text);
      pre.scrollTo(0, 0);
      copy.disabled = false;
    } catch {
      if (ticket === version) code.textContent = 'Source unavailable. Try reopening this file.';
    }
  }
  file.onchange = changeFile;
  copy.onclick = async () => {
    const ticket = version;
    try {
      await navigator.clipboard.writeText(code.textContent ?? '');
      if (ticket === version) copy.textContent = 'Copied';
    } catch {
      if (ticket !== version) return;
      const range = document.createRange();
      range.selectNodeContents(code);
      getSelection()?.removeAllRanges();
      getSelection()?.addRange(range);
      copy.textContent = 'Selected';
    }
  };
  return (selected: Card) => {
    entry = selected;
    const names = 'page' in entry
      ? guides[entry.id].files.map(file => 'labs/' + file)
      : [entry.id + '.ts', ...(entry.sources ?? []), 'stage.ts', 'rigid-group.ts', 'player.ts', 'orbit.ts',
      'frame-monitor.ts', 'local-audio.ts', 'catalog.ts', 'cards.ts', 'finder.ts', 'navigation.ts', 'main.ts', 'source.ts', 'brief.ts'];
    file.replaceChildren(...names.map(name => {
      const path = './' + name in sources ? './' + name : '../../docs/agent/code/' + name;
      return new Option(name.replace(/^labs\//, ''), path);
    }));
    void changeFile();
    dialog.showModal();
  };
}
