import js from '@eslint/js';
import tseslint from 'typescript-eslint';

const forbidden = ['window', 'document', 'fs', 'process'];
const forbiddenModules = ['fs', 'node:fs', 'fs/promises', 'node:fs/promises', 'process', 'node:process'];

export default tseslint.config(
  { ignores: ['**/dist/**', '**/node_modules/**'] },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    // Engine must stay free of DOM and Node APIs (Requirement 15.7).
    files: ['packages/engine/src/**/*.ts'],
    rules: {
      'no-restricted-globals': [
        'error',
        ...forbidden.map((name) => ({
          name,
          message: `The engine must not use "${name}" (no DOM or Node APIs).`,
        })),
      ],
      'no-restricted-imports': [
        'error',
        {
          paths: forbiddenModules.map((name) => ({
            name,
            message: `The engine must not import "${name}" (no DOM or Node APIs).`,
          })),
        },
      ],
    },
  },
);
