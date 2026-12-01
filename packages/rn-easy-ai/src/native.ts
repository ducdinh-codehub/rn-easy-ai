import { NitroModules } from 'react-native-nitro-modules';

import type { OnDeviceAI } from './specs/OnDeviceAI.nitro';

let instance: OnDeviceAI | undefined;

/** The native module, created on first use so importing the library stays cheap. */
export function native(): OnDeviceAI {
  instance ??= NitroModules.createHybridObject<OnDeviceAI>('OnDeviceAI');
  return instance;
}
