const path = require('path');
const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);

// Kokoro voice style packs bundled for the demo.
config.resolver.assetExts.push('f32');

// Use the library's TypeScript source instead of its built lib/, so edits show up without
// running `yarn build`.
const librarySrc = path.resolve(__dirname, '../packages/rn-easy-ai/src');
const libraryEntries = {
  'rn-easy-ai': 'index.ts',
  'rn-easy-ai/tts': 'tts/index.ts',
  'rn-easy-ai/voice': 'voice/index.ts',
  'rn-easy-ai/vision': 'vision/index.ts',
};
config.resolver.resolveRequest = (context, moduleName, platform) => {
  const entry = libraryEntries[moduleName];
  if (entry) return { type: 'sourceFile', filePath: path.join(librarySrc, entry) };
  return context.resolveRequest(context, moduleName, platform);
};

module.exports = config;
