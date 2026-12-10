import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// Build straight into the Python package so `agentvcr ui` serves it with no Node at runtime.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: { outDir: '../src/agentvcr/server/static', emptyOutDir: true },
  server: { proxy: { '/api': 'http://127.0.0.1:8800' } },
})
