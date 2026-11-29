// https://docs.expo.dev/guides/using-eslint/
const { defineConfig } = require('eslint/config');
const expoConfig = require('eslint-config-expo/flat');

module.exports = defineConfig([
  expoConfig,
  {
    // Keep imported game source untouched; lint its Rahyaab adapters in src/game instead.
    ignores: ['dist/*', 'src/integrated-games/**'],
  },
]);
