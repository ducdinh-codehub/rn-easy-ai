#!/usr/bin/env node
// Downloads the prebuilt sherpa-onnx + ONNX Runtime binaries for one platform into
// `<package>/prebuilt/<platform>/`. Called by the podspec (iOS) and build.gradle (Android),
// so app developers never run it by hand.
//
//   node scripts/download-prebuilt.js ios|android
//
// Archives are cached in ~/.cache/rn-easy-ai so clean builds don't re-download.

const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const pkgDir = path.resolve(__dirname, '..');
const pkg = require(path.join(pkgDir, 'package.json'));
const version = pkg.sherpaOnnxVersion;
const ortVersion = pkg.onnxruntimeVersion;
const releaseBase = `https://github.com/k2-fsa/sherpa-onnx/releases/download/v${version}`;

const platform = process.argv[2];
if (platform !== 'ios' && platform !== 'android') {
  console.error('Usage: download-prebuilt.js ios|android');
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
