// The extended gallery adds Helsinki streaming on explicit request.
import { createServer } from 'vite';

const gallery = await createServer({
  configFile: 'config/vite.gallery.config.ts',
  mode: 'collection',
  server: { host: '127.0.0.1', port: 5198, strictPort: true, open: false },
});
await gallery.listen();
gallery.printUrls();
