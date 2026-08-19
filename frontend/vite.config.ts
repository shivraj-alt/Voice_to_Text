import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Bind to all network interfaces (not just localhost) so other
    // devices on the same LAN can reach this dev server. The proxy
    // targets below stay "localhost:8000" on purpose -- that's the
    // backend on THIS machine (the proxy runs server-side here,
    // regardless of which device's browser is making the request), so
    // no change is needed there even when a second device connects.
    host: true,
    proxy: {
      "/api": "http://localhost:8000",
      "/ws": {
        target: "ws://localhost:8000",
        ws: true,
      },
      "/health": "http://localhost:8000",
      // Merged into the same backend process/port as STT.
      "/extract-api": {
        target: "http://localhost:8000",
        rewrite: (path) => path.replace(/^\/extract-api/, ""),
      },
    },
  },
});
