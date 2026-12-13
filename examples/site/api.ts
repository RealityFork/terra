import apiUrl from '../../packages/terra-experimental/dist/agent-kit/api.json?url&no-inline';
import { enableCopy } from './copy';

type SymbolEntry = {
  name: string; member?: string; kind: string; memberKind?: string;
  from: string[]; file: string; line: number; signature?: string; summary?: string; examples?: string[];
};

const examples = import.meta.glob<string>('../../docs/agent/code/*.ts', { query: '?raw', import: 'default' });
const byId = (id: string) => document.getElementById(id)!;
const query = byId('query') as HTMLInputElement;
const filter = byId('entry') as HTMLSelectElement;
const matches = byId('matches');
const more = byId('more');
const label = (item: SymbolEntry) => item.name + (item.member ? '.' + item.member : '');
const params = new URLSearchParams(location.search);
const pageSize = 40;
let items: SymbolEntry[] = [], results: SymbolEntry[] = [], visible = 0;

function showExamples(paths: string[]) {
  const box = byId('examples');
  box.replaceChildren();
  for (const path of paths) {
    const source = examples[path.replace('dist/agent-kit/', '../../')];
    if (!source) continue;
    const panel = document.createElement('details');
    const heading = document.createElement('summary');
    const code = document.createElement('pre');
    heading.textContent = path.split('/').pop() ?? path;
    panel.append(heading, code);
    panel.ontoggle = async () => {
      if (!panel.open || code.textContent) return;
      code.textContent = 'Loading example…';
      try { code.textContent = await source(); }
      catch { code.textContent = 'Open ' + path + ' in the Terra package.'; }
    };
    box.append(panel);
  }
  if (box.children.length) {
    const title = document.createElement('h3');
    title.textContent = 'Examples';
    box.prepend(title);
  }
}

function select(item: SymbolEntry, button: HTMLButtonElement) {
  matches.querySelector('[aria-current]')?.removeAttribute('aria-current');
  button.setAttribute('aria-current', 'true');
  byId('details').hidden = false;
  byId('kind').textContent = item.memberKind ?? item.kind;
  byId('symbol').textContent = label(item);
  byId('summary').textContent = item.summary ?? '';
  byId('signature').textContent = item.signature ?? '';
  byId('imports').textContent = item.from.map(from =>
    'import ' + (item.kind === 'type' ? 'type ' : '') + '{ ' + item.name + " } from '" + from + "'"
  ).join('\n');
  byId('file').textContent = item.file + ':' + item.line;
  byId('lookup').textContent = 'node packages/terra-experimental/dist/agent-kit/setup.mjs --find ' + label(item);
  showExamples(item.examples ?? []);
}

function appendMatches() {
  const end = Math.min(results.length, visible + pageSize);
  for (; visible < end; visible++) {
    const item = results[visible];
    const button = document.createElement('button');
    button.textContent = label(item);
    button.onclick = () => {
      select(item, button);
      if (matchMedia('(max-width:760px)').matches) byId('details').scrollIntoView();
    };
    matches.append(button);
    if (!visible) select(item, button);
  }
  more.hidden = visible >= results.length;
}

function search() {
  const term = query.value.trim().toLowerCase();
  const rank = (item: SymbolEntry) => {
    const key = label(item).toLowerCase();
    if (key === term || item.member?.toLowerCase() === term) return 0;
    return key.startsWith(term) ? 1 : 2;
  };
  results = items.filter(item => (!filter.value || item.from.includes(filter.value)) &&
    label(item).toLowerCase().includes(term)).sort((a,b) => rank(a) - rank(b));
  matches.replaceChildren();
  matches.scrollTop = visible = 0;
  byId('details').hidden = true;
  byId('count').textContent = results.length
    ? results.length.toLocaleString('en-US') + (results.length === 1 ? ' match' : ' matches')
    : 'No matches. Try a shorter name or another entry point.';
  appendMatches();
  const url = new URL(location.href);
  for (const [key, value] of [['q', query.value.trim()], ['from', filter.value]]) {
    if (value) url.searchParams.set(key, value);
    else url.searchParams.delete(key);
  }
  history.replaceState(null, '', url);
}

async function start() {
  (byId('raw') as HTMLAnchorElement).href = apiUrl;
  const response = await fetch(apiUrl);
  if (!response.ok) throw new Error('API index unavailable');
  items = (await response.json()).symbols;
  for (const name of new Set(items.flatMap(item => item.from))) filter.add(new Option(name, name));
  query.value = params.get('q') ?? '';
  filter.value = params.get('from') ?? '';
  if (filter.selectedIndex < 0) filter.selectedIndex = 0;
  query.oninput = filter.onchange = search;
  more.onclick = appendMatches;
  enableCopy();
  search();
}
document.querySelector('form')!.onsubmit = event => event.preventDefault();
start().catch(() => { byId('count').textContent = 'Could not open the index. Reload this page or download the JSON file.'; });
