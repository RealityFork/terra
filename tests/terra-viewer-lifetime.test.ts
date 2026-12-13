import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerLifetime } from '../src/terra/viewer/viewer-lifetime.ts';

test('closing blocks deferred frame rescheduling and destroys a late device', async () => {
  const frames: FrameRequestCallback[] = [];
  const lifetime = createViewerLifetime(callback => { frames.push(callback); return frames.length; });
  let resume!: () => void;
  const pending = new Promise<void>(resolve => { resume = resolve; });
  const frame = (async () => { await pending; lifetime.schedule(() => {}); })();
  let destroyed = 0;
  lifetime.close();
  resume();
  await frame;
  assert.equal(frames.length, 0);
  assert.equal(lifetime.adopt({ destroy() { destroyed++; } }), undefined);
  assert.equal(destroyed, 1);
});
