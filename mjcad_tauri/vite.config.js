import { defineConfig } from "vite";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [tailwindcss()],
  root: "src",
  build: { outDir: "../dist", emptyOutDir: true },
  optimizeDeps: { exclude: ["@mujoco/mujoco"] },
  server: { port: 5173, strictPort: true },
});
