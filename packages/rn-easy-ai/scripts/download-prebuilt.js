#!/usr/bin/env node
// Downloads the prebuilt sherpa-onnx + ONNX Runtime binaries for one platform into
// `<package>/prebuilt/<platform>/`. Called by the podspec (iOS) and build.gradle (Android),
// so app developers never run it by hand.
//
//   node scripts/download-prebuilt.js ios|android
//
// Archives are cached in ~/.cache/rn-easy-ai so clean builds don't re-download.

const { execFileSync } = require('node:child_process');
const crypto = require('node:crypto');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const pkgDir = path.resolve(__dirname, '..');
const pkg = require(path.join(pkgDir, 'package.json'));
const version = pkg.sherpaOnnxVersion;
const ortVersion = pkg.onnxruntimeVersion;
const releaseBase = `https://github.com/k2-fsa/sherpa-onnx/releases/download/v${version}`;

// SHA-256 of each release archive, from the GitHub release. The binaries are linked into
// every app that uses this library, so a corrupted or replaced archive must never be used.
// Add the new hashes here when bumping `sherpaOnnxVersion`.
const SHA256 = {
  '1.13.4': {
    ios: '596f33bff80046a52144745745fe54d55e8b23659d92209f5ab7d94c1259fe6d',
    android: '7983fc3de23f6e64148f2fb05fa94a2efaa8c0516cc1573383dc5c7d4d2a43b0',
  },
};

const platform = process.argv[2];
if (platform !== 'ios' && platform !== 'android') {
  console.error('Usage: download-prebuilt.js ios|android');
  process.exit(1);
}

const expectedHash = SHA256[version]?.[platform];
if (!expectedHash) {
  console.error(`[OnDeviceAI] No SHA-256 hash for sherpa-onnx ${version} (${platform}) in download-prebuilt.js.`);
  process.exit(1);
}

const outDir = path.join(pkgDir, 'prebuilt', platform);
const stamp = path.join(outDir, '.version');
if (fs.existsSync(stamp) && fs.readFileSync(stamp, 'utf8') === version) {
  process.exit(0);
}

const cacheDir = path.join(os.homedir(), '.cache', 'rn-easy-ai', version);
fs.mkdirSync(cacheDir, { recursive: true });

const archiveName = `sherpa-onnx-v${version}-${platform}.tar.bz2`;
const archive = path.join(cacheDir, archiveName);
if (!fs.existsSync(archive)) {
  console.log(`[OnDeviceAI] Downloading ${archiveName} (about 45 MB, once)...`);
  const partial = `${archive}.part`;
  execFileSync('curl', ['-fL', '--retry', '3', '-o', partial, `${releaseBase}/${archiveName}`], {
    stdio: 'inherit',
  });
  fs.renameSync(partial, archive);
}

const actualHash = crypto.createHash('sha256').update(fs.readFileSync(archive)).digest('hex');
if (actualHash !== expectedHash) {
  fs.rmSync(archive, { force: true });
  console.error(
    `[OnDeviceAI] ${archiveName} has SHA-256 ${actualHash}, expected ${expectedHash}. ` +
      'Deleted it. Run the build again to re-download; if this keeps happening, the file on GitHub has changed.',
  );
  process.exit(1);
}

const extractDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ondevice-ai-'));
try {
  execFileSync('tar', ['xjf', archive, '-C', extractDir], { stdio: 'inherit' });
  fs.rmSync(outDir, { recursive: true, force: true });
  fs.mkdirSync(outDir, { recursive: true });

  if (platform === 'ios') {
    const build = path.join(extractDir, 'build-ios');
    fs.cpSync(path.join(build, 'sherpa-onnx.xcframework'), path.join(outDir, 'sherpa-onnx.xcframework'), {
      recursive: true,
    });
    fs.cpSync(
      path.join(build, 'ios-onnxruntime', ortVersion, 'onnxruntime.xcframework'),
      path.join(outDir, 'onnxruntime.xcframework'),
      { recursive: true },
    );
  } else {
    // Only the C API and ONNX Runtime are needed. The JNI and C++ API libraries are for
    // apps that use sherpa-onnx's own Java/C++ wrappers.
    const jniLibs = path.join(extractDir, 'jniLibs');
    for (const abi of fs.readdirSync(jniLibs)) {
      const abiOut = path.join(outDir, 'jniLibs', abi);
      fs.mkdirSync(abiOut, { recursive: true });
      for (const lib of ['libonnxruntime.so', 'libsherpa-onnx-c-api.so']) {
        fs.copyFileSync(path.join(jniLibs, abi, lib), path.join(abiOut, lib));
      }
    }
  }
  fs.writeFileSync(stamp, version);
  console.log(`[OnDeviceAI] sherpa-onnx ${version} / ONNX Runtime ${ortVersion} ready for ${platform}.`);
} finally {
  fs.rmSync(extractDir, { recursive: true, force: true });
}
