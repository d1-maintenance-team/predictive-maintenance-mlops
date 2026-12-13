import { defineConfig } from "vite";

export default defineConfig({
  base: "/",
  server: {
    port: 5173,
    proxy: {
      "/api": "http://localhost:8000",
      "/health": "http://localhost:8000",
      "/alerts": "http://localhost:8000",
      "/metrics": "http://localhost:8000",
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ["three"],
          motion: ["gsap", "lenis"],
        },
      },
    },
  },
});
