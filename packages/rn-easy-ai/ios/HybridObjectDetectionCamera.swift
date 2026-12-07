import AVFoundation
import CxxStdlib
import NitroModules
import UIKit

/// Camera preview with an object detector running on its frames. Frames go from
/// AVFoundation straight to the C++ detector (cpp/CameraDetector.hpp); only the
/// results reach JS, a few times a second.
final class HybridObjectDetectionCamera: HybridObjectDetectionCameraSpec {
  // MARK: Props (set on the main thread by React)

  var modelPath: String = ""
  var inputSize: Double = 640
  var labels: [String] = []
  var threshold: Double = 0.5 { didSet { settings.update { $0.threshold = Float(threshold) } } }
  var maxResults: Double = 20 { didSet { settings.update { $0.maxResults = Int32(maxResults) } } }
  var showBoxes: Bool = true
  var facing: CameraFacing = .back
  var isActive: Bool = true
  var region: CameraRegion? {
    didSet {
      let rect = region.map { CGRect(x: $0.x, y: $0.y, width: $0.width, height: $0.height) }
      settings.update { $0.region = rect }
      view.region = rect
    }
  }
  var onDetections: ((_ event: CameraDetectionEvent) -> Void)?
  var onError: ((_ message: String) -> Void)?

  // MARK: Views

  lazy var view: CameraPreviewView = {
    let view = CameraPreviewView()
    // The camera queue needs the view size to turn `region` into frame pixels.
    view.onLayout = { [weak self] size in self?.settings.update { $0.viewSize = size } }
    return view
  }()

  // MARK: State

  private let session = AVCaptureSession()
  private let sessionQueue = DispatchQueue(label: "rn-easy-ai.camera.session")
  private let videoQueue = DispatchQueue(label: "rn-easy-ai.camera.frames", qos: .userInitiated)
  private let output = AVCaptureVideoDataOutput()
  private lazy var frameReceiver = FrameReceiver { [weak self] buffer in self?.process(buffer) }
  private let settings = Locked(FrameSettings())

  private var configuredFacing: CameraFacing?
  private var loadedModel: (path: String, size: Int)?
  private var rotationCoordinator: AnyObject?
  private var lastEventTime: CFTimeInterval = 0
  private var frameTimes: [CFTimeInterval] = []

  // MARK: Lifecycle

  func afterUpdate() {
    view.overlay.isHidden = !showBoxes
    let wanted = (path: modelPath, size: Int(inputSize))
    if !modelPath.isEmpty, loadedModel?.path != wanted.path || loadedModel?.size != wanted.size {
      loadedModel = wanted
      loadDetector(path: wanted.path, inputSize: wanted.size)
    }
    let facing = self.facing
    let active = isActive
    sessionQueue.async { [weak self] in
      guard let self else { return }
      if self.configuredFacing != facing { self.configure(facing: facing) }
      if active && !self.session.isRunning { self.startWhenAllowed() }
      if !active && self.session.isRunning { self.session.stopRunning() }
    }
  }

  func onDropView() {
    sessionQueue.async { [session] in session.stopRunning() }
    // Frames still in flight finish first: destroy waits for the detector's lock.
    let handle = settings.update { s -> Int64 in
      let old = s.detector
      s.detector = 0
      return old
    }
    if handle != 0 { videoQueue.async { margelo.nitro.ondeviceai.cameraDetectorDestroy(handle) } }
  }

  // MARK: Model

  private func loadDetector(path: String, inputSize: Int) {
    DispatchQueue.global(qos: .userInitiated).async { [weak self] in
      var error = std.string()
      let handle = margelo.nitro.ondeviceai.cameraDetectorCreate(std.string(path), Int32(inputSize), 4, &error)
      guard let self else {
        if handle != 0 { margelo.nitro.ondeviceai.cameraDetectorDestroy(handle) }
        return
      }
      if handle == 0 {
        self.report(error: String(error))
        return
      }
      let old = self.settings.update { s -> Int64 in
        let old = s.detector
        s.detector = handle
        return old
      }
      if old != 0 { margelo.nitro.ondeviceai.cameraDetectorDestroy(old) }
    }
  }

  // MARK: Camera

  private func startWhenAllowed() {
    switch AVCaptureDevice.authorizationStatus(for: .video) {
    case .authorized:
      session.startRunning()
    case .notDetermined:
      AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
        guard let self else { return }
        if granted {
          self.sessionQueue.async { if self.isActive { self.session.startRunning() } }
        } else {
          self.report(error: "Camera permission was denied.")
        }
      }
    default:
      report(error: "Camera permission was denied. Enable it in Settings.")
    }
  }

  /// Runs on `sessionQueue`.
  private func configure(facing: CameraFacing) {
    session.beginConfiguration()
    defer { session.commitConfiguration() }
    session.inputs.forEach { session.removeInput($0) }
    if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }

    let position: AVCaptureDevice.Position = facing == .front ? .front : .back
    guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position),
          let input = try? AVCaptureDeviceInput(device: device),
          session.canAddInput(input) else {
      report(error: "No \(facing == .front ? "front" : "back") camera is available.")
      return
    }
    session.addInput(input)

    if !session.outputs.contains(output), session.canAddOutput(output) {
      output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
      // While the detector is busy, newer frames replace older ones instead of queueing up.
      output.alwaysDiscardsLateVideoFrames = true
      output.setSampleBufferDelegate(frameReceiver, queue: videoQueue)
      session.addOutput(output)
    }

    configuredFacing = facing
    settings.update { $0.mirror = facing == .front }
    DispatchQueue.main.async { [weak self] in
      guard let self else { return }
      self.view.previewLayer.session = self.session
      self.view.previewLayer.videoGravity = .resizeAspectFill
      if #available(iOS 17.0, *) {
        self.rotationCoordinator = AVCaptureDevice.RotationCoordinator(device: device,
                                                                      previewLayer: self.view.previewLayer)
      }
    }
  }

  /// Degrees to turn sensor frames clockwise so they are upright on screen.
  private func frameRotation() -> Int32 {
    var angle: CGFloat = 90 // portrait
    if #available(iOS 17.0, *), let coordinator = rotationCoordinator as? AVCaptureDevice.RotationCoordinator {
      angle = coordinator.videoRotationAngleForHorizonLevelCapture
    }
    let rounded = (Int((angle / 90).rounded()) * 90 % 360 + 360) % 360
    return Int32(rounded)
  }

  // MARK: Frames (videoQueue)

  private func process(_ sampleBuffer: CMSampleBuffer) {
    let s = settings.read()
    guard s.detector != 0, let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

    CVPixelBufferLockBaseAddress(pixels, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(pixels) else { return }
    let width = CVPixelBufferGetWidth(pixels)
    let height = CVPixelBufferGetHeight(pixels)
    let bytesPerRow = CVPixelBufferGetBytesPerRow(pixels)

    let rotation = frameRotation()
    let upright = rotation == 90 || rotation == 270
      ? CGSize(width: height, height: width) : CGSize(width: width, height: height)
    let crop = s.region.map { regionInFrame($0, viewSize: s.viewSize, frameSize: upright) } ?? .zero

    let result = margelo.nitro.ondeviceai.cameraDetectorRun(
      s.detector, base.assumingMemoryBound(to: UInt8.self), bytesPerRow * height, Int32(width), Int32(height),
      bytesPerRow, .BGRA, rotation, s.mirror, s.threshold, s.maxResults,
      Int32(crop.minX), Int32(crop.minY), Int32(crop.width), Int32(crop.height))

    let error = String(result.error)
    if !error.isEmpty {
      report(error: error)
      return
    }
    let objects = result.detections.map {
      CameraDetectedObject(labelId: Double($0.labelId), score: Double($0.score), x: Double($0.x),
                           y: Double($0.y), width: Double($0.width), height: Double($0.height))
    }
    let frameSize = CGSize(width: Int(result.frameWidth), height: Int(result.frameHeight))

    let now = CACurrentMediaTime()
    frameTimes.append(now)
    frameTimes.removeAll { now - $0 > 1 }
    let fps = Double(frameTimes.count)

    DispatchQueue.main.async { [weak self] in
      guard let self, self.showBoxes else { return }
      self.view.draw(objects: objects, frameSize: frameSize, labels: self.labels)
    }
    // JS gets about 10 updates a second, which is plenty for UI and keeps the bridge quiet.
    if now - lastEventTime >= 0.1, let onDetections {
      lastEventTime = now
      onDetections(CameraDetectionEvent(objects: objects, frameWidth: Double(frameSize.width),
                                        frameHeight: Double(frameSize.height), inferenceMs: result.milliseconds,
                                        fps: fps))
    }
  }

  /**
   * `region` (fractions of the view) in pixels of the upright frame. The preview shows the
   * frame with `.resizeAspectFill`: scaled to cover the view, centered, edges cut off.
   */
  private func regionInFrame(_ region: CGRect, viewSize: CGSize, frameSize: CGSize) -> CGRect {
    guard viewSize.width > 0, viewSize.height > 0 else { return .zero }
    let scale = max(viewSize.width / frameSize.width, viewSize.height / frameSize.height)
    let dx = (viewSize.width - frameSize.width * scale) / 2
    let dy = (viewSize.height - frameSize.height * scale) / 2
    let rect = CGRect(x: (region.minX * viewSize.width - dx) / scale,
                      y: (region.minY * viewSize.height - dy) / scale,
                      width: region.width * viewSize.width / scale,
                      height: region.height * viewSize.height / scale)
    let visible = rect.intersection(CGRect(origin: .zero, size: frameSize))
    // Nothing of the region is on the frame: search the whole frame rather than nothing.
    return visible.isNull || visible.isEmpty ? .zero : visible.integral
  }

  private func report(error: String) {
    onError?(error)
  }
}

// MARK: - Helpers

struct FrameSettings {
  var detector: Int64 = 0
  var threshold: Float = 0.5
  var maxResults: Int32 = 20
  var mirror = false
  /** `region` prop, as fractions of the view. */
  var region: CGRect?
  var viewSize: CGSize = .zero
}

/// A value shared between the main thread and the camera queue.
final class Locked<Value> {
  private var value: Value
  private let lock = NSLock()
  init(_ value: Value) { self.value = value }
  func read() -> Value {
    lock.lock(); defer { lock.unlock() }
    return value
  }
  @discardableResult
  func update<T>(_ body: (inout Value) -> T) -> T {
    lock.lock(); defer { lock.unlock() }
    return body(&value)
  }
}

/// AVFoundation delegates must be NSObjects; the Nitro view class can't be one.
final class FrameReceiver: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
  private let onFrame: (CMSampleBuffer) -> Void
  init(onFrame: @escaping (CMSampleBuffer) -> Void) { self.onFrame = onFrame }
  func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                     from connection: AVCaptureConnection) {
    onFrame(sampleBuffer)
  }
}

/// The preview, with boxes drawn on a layer above it.
final class CameraPreviewView: UIView {
  override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
  var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
  let overlay = CALayer()
  /** Dims everything outside `region` and outlines it. */
  private let regionLayer = CAShapeLayer()
  var region: CGRect? { didSet { updateRegionLayer() } }
  var onLayout: ((CGSize) -> Void)?
  private var boxLayers: [(box: CAShapeLayer, text: CATextLayer)] = []

  override init(frame: CGRect) {
    super.init(frame: frame)
    backgroundColor = .black
    regionLayer.fillRule = .evenOdd
    regionLayer.fillColor = UIColor.black.withAlphaComponent(0.45).cgColor
    regionLayer.strokeColor = UIColor.white.cgColor
    regionLayer.lineWidth = 2
    layer.addSublayer(regionLayer)
    layer.addSublayer(overlay)
  }

  required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }

  override func layoutSubviews() {
    super.layoutSubviews()
    overlay.frame = bounds
    updateRegionLayer()
    onLayout?(bounds.size)
  }

  private func updateRegionLayer() {
    CATransaction.begin()
    CATransaction.setDisableActions(true)
    defer { CATransaction.commit() }
    regionLayer.frame = bounds
    guard let region else {
      regionLayer.path = nil
      return
    }
    let hole = CGRect(x: region.minX * bounds.width, y: region.minY * bounds.height,
                      width: region.width * bounds.width, height: region.height * bounds.height)
    let path = UIBezierPath(rect: bounds)
    path.append(UIBezierPath(roundedRect: hole, cornerRadius: 12))
    regionLayer.path = path.cgPath
  }

  /// Draws `objects` (in upright frame pixels) the way `.resizeAspectFill` shows the frame.
  func draw(objects: [CameraDetectedObject], frameSize: CGSize, labels: [String]) {
    guard frameSize.width > 0, frameSize.height > 0 else { return }
    let scale = max(bounds.width / frameSize.width, bounds.height / frameSize.height)
    let dx = (bounds.width - frameSize.width * scale) / 2
    let dy = (bounds.height - frameSize.height * scale) / 2

    CATransaction.begin()
    CATransaction.setDisableActions(true)
    while boxLayers.count < objects.count {
      let box = CAShapeLayer()
      box.fillColor = UIColor.clear.cgColor
      box.strokeColor = UIColor.systemGreen.cgColor
      box.lineWidth = 3
      let text = CATextLayer()
      text.fontSize = 13
      text.foregroundColor = UIColor.black.cgColor
      text.backgroundColor = UIColor.systemGreen.cgColor
      text.contentsScale = UIScreen.main.scale
      overlay.addSublayer(box)
      overlay.addSublayer(text)
      boxLayers.append((box, text))
    }
    for (i, layers) in boxLayers.enumerated() {
      guard i < objects.count else {
        layers.box.isHidden = true
        layers.text.isHidden = true
        continue
      }
      let o = objects[i]
      let rect = CGRect(x: o.x * scale + dx, y: o.y * scale + dy, width: o.width * scale, height: o.height * scale)
      layers.box.path = UIBezierPath(rect: rect).cgPath
      layers.box.isHidden = false
      let id = Int(o.labelId)
      let name = id >= 0 && id < labels.count ? labels[id] : "class \(id)"
      let caption = " \(name) \(Int(o.score * 100))% "
      layers.text.string = caption
      let textWidth = (caption as NSString).size(withAttributes: [.font: UIFont.systemFont(ofSize: 13)]).width
      layers.text.frame = CGRect(x: rect.minX, y: max(rect.minY - 18, 0), width: textWidth, height: 18)
      layers.text.isHidden = false
    }
    CATransaction.commit()
  }
}
