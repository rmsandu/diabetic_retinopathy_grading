import { defineConfig } from "@lovable.dev/vite-tanstack-config";
const base = process.env["DEMO_BASE"] ?? "/";
export default defineConfig({
  tanstackStart: {
    server: { entry: "server" },
    spa: { enabled: true },
    router: { basepath: base },
  },
  nitro: false,
  vite: { base },
});
