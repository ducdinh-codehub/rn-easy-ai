import type { HybridView, HybridViewMethods, HybridViewProps } from 'react-native-nitro-modules';

// A camera preview that runs an object detector on its frames natively: the camera, the
// model and the boxes never go through JS. Results reach JS a few times a second.

/** One detection, in pixels of the upright camera frame. */
export interface CameraDetectedObject {
  labelId: number;
  score: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface CameraDetectionEvent {
  objects: CameraDetectedObject[];
  /** Size of the upright frame the boxes refer to. */
  frameWidth: number;
  frameHeight: number;
  /** Time spent on the last frame (preprocessing + model), in milliseconds. */
  inferenceMs: number;
  /** Frames processed per second, averaged over the last second. */
  fps: number;
}

export type CameraFacing = 'back' | 'front';

/** A rectangle as fractions (0-1) of the camera view: `{ x: 0.15, y: 0.3, width: 0.7, height: 0.4 }`. */
export interface CameraRegion {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ObjectDetectionCameraProps extends HybridViewProps {
  /** Local path or file:// URI of the detection model. */
  modelPath: string;
  /** Side of the square image the model takes. */
  inputSize: number;
  /** Class names, indexed by label id. Used for the drawn boxes. */
  labels: string[];
  threshold: number;
  maxResults: number;
  /** Draw boxes and labels over the preview natively. */
  showBoxes: boolean;
  facing: CameraFacing;
  /** False stops the camera, e.g. when the screen is not visible. */
  isActive: boolean;
  /**
   * Only look for objects inside this part of the view. The model then sees just this
   * rectangle at full resolution. It is outlined on screen and the rest is dimmed.
   */
  region?: CameraRegion;
  onDetections?: (event: CameraDetectionEvent) => void;
  onError?: (message: string) => void;
}

export interface ObjectDetectionCameraMethods extends HybridViewMethods {}

export type ObjectDetectionCamera = HybridView<
  ObjectDetectionCameraProps,
  ObjectDetectionCameraMethods,
  { ios: 'swift' }
>;
