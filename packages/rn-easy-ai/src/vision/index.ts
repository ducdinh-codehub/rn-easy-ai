export {
  ObjectDetector,
  parseDetections,
  type Box,
  type DetectOptions,
  type Detection,
  type DetectionModelId,
  type LoadDetectorOptions,
  type RawDetections,
} from './objectDetector';
export { COCO_LABELS, type CocoLabel } from './labels';
export {
  ObjectDetectionCamera,
  type CameraDetections,
  type ObjectDetectionCameraProps,
} from './ObjectDetectionCamera';
export type { CameraFacing, CameraRegion } from '../specs/ObjectDetectionCamera.nitro';
