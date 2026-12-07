import { useEffect, useMemo, useRef, useState } from 'react';
import { Platform, StyleSheet, Text, View, type StyleProp, type ViewStyle } from 'react-native';
import { callback, getHostComponent, type ViewConfig } from 'react-native-nitro-modules';

import { ModelManager, type DownloadProgress } from '../core/modelManager';
import { DETECTION_MODELS } from '../core/models';
import type {
  CameraDetectionEvent,
  CameraFacing,
  CameraRegion,
  ObjectDetectionCameraMethods,
  ObjectDetectionCameraProps as NativeProps,
} from '../specs/ObjectDetectionCamera.nitro';
import { COCO_LABELS } from './labels';
import type { Detection, DetectionModelId } from './objectDetector';

// Same as nitrogen/generated/shared/json/ObjectDetectionCameraConfig.json (a test keeps
// them in sync). Inlined because the published lib/ folder can't reach nitrogen/ by a
// relative import.
export const OBJECT_DETECTION_CAMERA_VIEW_CONFIG: ViewConfig<NativeProps> = {
  uiViewClassName: 'ObjectDetectionCamera',
  supportsRawText: false,
  bubblingEventTypes: {},
  directEventTypes: {},
  validAttributes: {
    modelPath: true,
    inputSize: true,
    labels: true,
    threshold: true,
    maxResults: true,
    showBoxes: true,
    facing: true,
    isActive: true,
    region: true,
    onDetections: true,
    onError: true,
    hybridRef: true,
  } as ViewConfig<NativeProps>['validAttributes'],
};

let NativeCamera: ReturnType<typeof getHostComponent<NativeProps, ObjectDetectionCameraMethods>> | undefined;

export interface CameraDetections {
  objects: Detection[];
  /** Size of the upright camera frame the boxes refer to. */
  frameWidth: number;
  frameHeight: number;
  /** Time the last frame took (preprocessing + model), in milliseconds. */
  inferenceMs: number;
  /** Frames processed per second. */
  fps: number;
}

export interface ObjectDetectionCameraProps {
  /** Defaults to `dfine-n-coco`. Downloaded the first time. */
  model?: DetectionModelId;
  /** Minimum score to keep. Defaults to 0.5. */
  threshold?: number;
  /** At most this many objects per frame. Defaults to 20. */
  maxResults?: number;
  /** Draw boxes and labels over the preview. Defaults to true. */
  showBoxes?: boolean;
  /** Defaults to `back`. */
  facing?: CameraFacing;
  /** Set to false to stop the camera, e.g. when the screen is not visible. Defaults to true. */
  isActive?: boolean;
  /**
   * Only look for objects inside this rectangle, given as fractions (0-1) of the view, e.g. a
   * centered box: `{ x: 0.15, y: 0.3, width: 0.7, height: 0.4 }`. The model sees just this part
   * at full resolution, so it is also better at small objects there. It is outlined on screen
   * and the rest is dimmed. Boxes are still in whole-frame pixels.
   */
  region?: CameraRegion;
  /** Called about 10 times a second with the latest objects. */
  onDetections?: (result: CameraDetections) => void;
  /** Model download progress, the first time the model is used. */
  onModelProgress?: (progress: DownloadProgress) => void;
  /** Camera permission denied, model download failed, and similar problems. */
  onError?: (message: string) => void;
  style?: StyleProp<ViewStyle>;
}

/**
 * A live camera preview that finds objects in real time, fully on device. The camera,
 * the model and the boxes all run natively; JS only receives the results.
 *
 * ```tsx
 * <ObjectDetectionCamera style={{ flex: 1 }} onDetections={({ objects }) => setObjects(objects)} />
 * ```
 *
 * iOS only for now. Add `NSCameraUsageDescription` to Info.plist.
 */
export function ObjectDetectionCamera({
  model = 'dfine-n-coco',
  threshold = 0.5,
  maxResults = 20,
  showBoxes = true,
  facing = 'back',
  isActive = true,
  region,
  onDetections,
  onModelProgress,
  onError,
  style,
}: ObjectDetectionCameraProps) {
  const [modelPath, setModelPath] = useState('');
  // Latest callbacks in refs, so the native callbacks below never need to change.
  const handlers = useRef({ onDetections, onModelProgress, onError });
  handlers.current = { onDetections, onModelProgress, onError };

  const spec = DETECTION_MODELS.find((m) => m.id === model);
  const supported = Platform.OS === 'ios';

  useEffect(() => {
    if (!supported) {
      handlers.current.onError?.('ObjectDetectionCamera is only available on iOS for now.');
      return;
    }
    let cancelled = false;
    setModelPath('');
    ModelManager.ensure(model, { onProgress: (p) => handlers.current.onModelProgress?.(p) })
      .then((path) => !cancelled && setModelPath(path))
      .catch((e: unknown) => !cancelled && handlers.current.onError?.(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [model, supported]);

  const nativeCallbacks = useMemo(
    () => ({
      onDetections: callback((event: CameraDetectionEvent) => {
        handlers.current.onDetections?.({
          objects: event.objects.map((o) => ({
            label: COCO_LABELS[o.labelId] ?? `class ${o.labelId}`,
            labelId: o.labelId,
            score: o.score,
            box: { x: o.x, y: o.y, width: o.width, height: o.height },
          })),
          frameWidth: event.frameWidth,
          frameHeight: event.frameHeight,
          inferenceMs: event.inferenceMs,
          fps: event.fps,
        });
      }),
      onError: callback((message: string) => handlers.current.onError?.(message)),
    }),
    [],
  );

  if (!supported || !spec) {
    return (
      <View style={[styles.unsupported, style]}>
        <Text style={styles.unsupportedText}>
          {spec ? 'Live object detection is only available on iOS for now.' : `Unknown model "${model}".`}
        </Text>
      </View>
    );
  }

  NativeCamera ??= getHostComponent<NativeProps, ObjectDetectionCameraMethods>(
    'ObjectDetectionCamera',
    () => OBJECT_DETECTION_CAMERA_VIEW_CONFIG,
  );
  return (
    <NativeCamera
      style={style}
      modelPath={modelPath}
      inputSize={spec.inputSize}
      labels={COCO_LABELS as unknown as string[]}
      threshold={threshold}
      maxResults={maxResults}
      showBoxes={showBoxes}
      facing={facing}
      isActive={isActive}
      region={region}
      onDetections={nativeCallbacks.onDetections}
      onError={nativeCallbacks.onError}
    />
  );
}

const styles = StyleSheet.create({
  unsupported: { alignItems: 'center', justifyContent: 'center', backgroundColor: '#000' },
  unsupportedText: { color: '#fff', padding: 16, textAlign: 'center' },
});
