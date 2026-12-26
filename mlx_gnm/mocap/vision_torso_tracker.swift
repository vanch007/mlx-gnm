import Foundation
import AVFoundation
import Vision
import CoreVideo

// Native Apple Neural Engine 2D Human Body Pose + Person Segmentation extractor
// for pixel-accurate dance hip-sway (`摇臀`), pelvis tilt, and waist S-curve recovery.
// Usage: vision_torso_tracker <video_path> <out_json_path>

let args = CommandLine.arguments
guard args.count >= 3 else {
    fputs("Usage: vision_torso_tracker <video_path> <out_json_path>\n", stderr)
    exit(1)
}
let videoURL = URL(fileURLWithPath: args[1])
let outURL = URL(fileURLWithPath: args[2])

let asset = AVURLAsset(url: videoURL)
guard let track = asset.tracks(withMediaType: .video).first else {
    fputs("Error: no video track in \(args[1])\n", stderr)
    exit(2)
}

let reader = try AVAssetReader(asset: asset)
let outputSettings: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
]
let output = AVAssetReaderTrackOutput(track: track, outputSettings: outputSettings)
reader.add(output)
reader.startReading()

let segReq = VNGeneratePersonSegmentationRequest()
segReq.qualityLevel = .balanced
segReq.outputPixelFormat = kCVPixelFormatType_OneComponent8

let poseReq = VNDetectHumanBodyPoseRequest()

let jointMap: [(String, VNHumanBodyPoseObservation.JointName)] = [
    ("neck", .neck),
    ("root", .root),
    ("l_sh", .leftShoulder),
    ("r_sh", .rightShoulder),
    ("l_hip", .leftHip),
    ("r_hip", .rightHip),
    ("l_knee", .leftKnee),
    ("r_knee", .rightKnee),
    ("l_elb", .leftElbow),
    ("r_elb", .rightElbow),
    ("l_wri", .leftWrist),
    ("r_wri", .rightWrist),
]

var framesOut: [[String: Any]] = []
var lastCenterX: Double = 0.5
var idx = 0
let t0 = Date()

while let sample = output.copyNextSampleBuffer() {
    guard let pb = CMSampleBufferGetImageBuffer(sample) else { continue }
    let handler = VNImageRequestHandler(cvPixelBuffer: pb, orientation: .up, options: [:])
    try? handler.perform([segReq, poseReq])

    // Multi-person safe: select the detected person closest to previous torso X (or image center on frame 0)
    var poseDict: [String: [Double]] = [:]
    if let results = poseReq.results, !results.isEmpty {
        var bestObs = results[0]
        if results.count > 1 {
            var bestDist = Double.greatestFiniteMagnitude
            for obs in results {
                if let pt = try? obs.recognizedPoint(.neck), pt.confidence > 0.1 {
                    let d = abs(Double(pt.location.x) - lastCenterX)
                    if d < bestDist {
                        bestDist = d
                        bestObs = obs
                    }
                }
            }
        }
        for (name, jn) in jointMap {
            if let pt = try? bestObs.recognizedPoint(jn), pt.confidence > 0.08 {
                poseDict[name] = [Double(pt.location.x), Double(1.0 - pt.location.y), Double(pt.confidence)]
            }
        }
        if let nk = poseDict["neck"] {
            lastCenterX = nk[0]
        }
    }

    // Extract 64 horizontal person-mask intervals choosing the foreground span closest to torso center
    var rowsOut: [[Double]] = []
    if let maskBuf = segReq.results?.first?.pixelBuffer {
        CVPixelBufferLockBaseAddress(maskBuf, .readOnly)
        let mw = CVPixelBufferGetWidth(maskBuf)
        let mh = CVPixelBufferGetHeight(maskBuf)
        let stride = CVPixelBufferGetBytesPerRow(maskBuf)
        if let base = CVPixelBufferGetBaseAddress(maskBuf) {
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let bins = 64
            let targetX = lastCenterX * Double(mw)
            for b in 0..<bins {
                let yn = (Double(b) + 0.5) / Double(bins)
                let ry = min(mh - 1, max(0, Int(yn * Double(mh))))
                let rowPtr = ptr + ry * stride
                var bestL = -1, bestR = -1
                var bestScore = -1.0
                var curL = -1
                for x in 0...mw {
                    let on = (x < mw) && (rowPtr[x] > 128)
                    if on {
                        if curL < 0 { curL = x }
                    } else if curL >= 0 {
                        let w = x - curL
                        let mid = 0.5 * Double(curL + x - 1)
                        let distPenalty = abs(mid - targetX) / max(Double(mw), 1.0)
                        let score = Double(w) / max(Double(mw), 1.0) - 0.65 * distPenalty
                        if score > bestScore {
                            bestScore = score
                            bestL = curL
                            bestR = x - 1
                        }
                        curL = -1
                    }
                }
                if bestL >= 0 {
                    rowsOut.append([yn, Double(bestL) / Double(mw), Double(bestR) / Double(mw)])
                } else {
                    rowsOut.append([yn, -1.0, -1.0])
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(maskBuf, .readOnly)
    }

    framesOut.append(["f": idx, "pose": poseDict, "rows": rowsOut])
    idx += 1
}

let elapsed = Date().timeIntervalSince(t0)
let payload: [String: Any] = ["num_frames": idx, "seconds": elapsed, "frames": framesOut]
let data = try JSONSerialization.data(withJSONObject: payload)
try data.write(to: outURL)
print(String(format: "vision_torso_tracker: %d frames in %.2fs (%.1f fps)", idx, elapsed, Double(idx) / max(elapsed, 0.001)))
