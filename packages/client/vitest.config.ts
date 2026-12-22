import { defineConfig } from 'vitest/config';

// Default environment is node. UI example tests that need a DOM opt in per file
// with a `// @vitest-environment jsdom` docblock comment (jsdom is installed).
export default defineConfig({
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
});
