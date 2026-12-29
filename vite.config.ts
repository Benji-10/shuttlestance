import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const currentDataRoot = process.env.SHUTTLESTANCE_DATA_DIR || path.join(os.homedir(), '.shuttlestance');
const legacyDataRoot = process.env.RALLYSCOPE_DATA_DIR || path.join(os.homedir(), '.rallyscope');
const defaultDataRoot = !process.env.SHUTTLESTANCE_DATA_DIR && !fs.existsSync(currentDataRoot) && fs.existsSync(legacyDataRoot) ? legacyDataRoot : currentDataRoot;
const tokenFile = process.env.ENGINE_TOKEN_FILE || path.join(defaultDataRoot, '.local', 'engine-token');
const engineUrl = process.env.ENGINE_URL || 'http://127.0.0.1:8765';

export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: 3000,
    strictPort: true,
    proxy: {
      '/api': {
        target: engineUrl,
        changeOrigin: false,
        configure(proxy) {
          proxy.on('proxyReq', (proxyReq) => {
            // Local preview proxy only. The Netlify build uses explicit pairing instead.
            try {
              const token = fs.readFileSync(tokenFile, 'utf8').trim();
              proxyReq.setHeader('Authorization', `Bearer ${token}`);
            } catch {
              // Engine will return 503 until pairing is available.
            }
          });
        },
      },
    },
  },
});
