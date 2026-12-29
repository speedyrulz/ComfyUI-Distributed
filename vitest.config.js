import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["tests/web/**/*.test.js", "tests/claude/**/*.test.js"],
    environment: "node",
  },
});
