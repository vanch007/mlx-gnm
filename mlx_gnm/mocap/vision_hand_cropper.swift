import Foundation
import AVFoundation
import Vision
import CoreVideo
import CoreImage
import CoreGraphics

// High-resolution true-square CGImage per-hand 21-keypoint tracker running natively on Apple Neural Engine.
// NOTE: Uses true 1:1 pixel-square CIImage/CGImage crops (NEVER `req.regionOfInterest`) because
// VNDetectHumanHandPoseRequest with `regionOfInterest` on non-square portrait videos distorts Y scale!
// Usage: vision_hand_cropper <video_path> <boxes_json> <out_json>
// boxes_json: [ [ [lx0,ly0,lx1,ly1], [rx0,ry0,rx1,ry1] ], ... ] in normalized [0..1] top-left coords.

let args = CommandLine.arguments
guard args.count >= 4 else {
    fputs("Usage: vision_hand_cropper <video_path> <boxes_json> <out_json>\n", stderr)
    exit(1)
}
let videoURL = URL(fileURLWithPath: args[1])
let boxesData = try Data(contentsOf: URL(fileURLWithPath: args[2]))
let boxes = try JSONSerialization.jsonObject(with: boxesData) as! [[[Double]]]
let outURL = URL(fileURLWithPath: args[3])

let asset = AVURLAsset(url: videoURL)
guard let track = asset.tracks(withMediaType: .video).first else {
    fputs("No video track\n", stderr); exit(2)
}
let reader = try AVAssetReader(asset: asset)
let output = AVAssetReaderTrackOutput(
    track: track,
    outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
)
reader.add(output)
reader.startReading()

let jointKeys: [VNHumanHandPoseObservation.JointName] = [
    .wrist,
    .thumbCMC, .thumbMP, .thumbIP, .thumbTip,
    .indexMCP, .indexPIP, .indexDIP, .indexTip,
    .middleMCP, .middlePIP, .middleDIP, .middleTip,
    .ringMCP, .ringPIP, .ringDIP, .ringTip,
    .littleMCP, .littlePIP, .littleDIP, .littleTip,
]

let ciContext = CIContext(options: [.useSoftwareRenderer: false])
let req = VNDetectHumanHandPoseRequest()
req.maximumHandCount = 2

var framesOut: [[[[Double]]]] = []
var idx = 0
let t0 = Date()

while let sample = output.copyNextSampleBuffer() {
    guard let pb = CMSampleBufferGetImageBuffer(sample) else { continue }
    let fullCI = CIImage(cvPixelBuffer: pb)
    let W = Double(fullCI.extent.width)
    let H = Double(fullCI.extent.height)
    let minDim = min(W, H)

    var twoHands: [[[Double]]] = []
    if idx < boxes.count && W > 32.0 && H > 32.0 {
        for side in 0..<2 {
            let b = boxes[idx][side]
            let x0 = max(0.0, min(1.0, b[0]))
            let y0 = max(0.0, min(1.0, b[1]))
            let x1 = max(x0, min(1.0, b[2]))
            let y1 = max(y0, min(1.0, b[3]))
            var handPts = Array(repeating: [0.0, 0.0, 0.0], count: 21)
            if (x1 - x0) > 0.03 && (y1 - y0) > 0.03 {
                // Convert box to a true 1:1 square pixel crop centered on (cxPx, cyPx)
                let cxPx = 0.5 * (x0 + x1) * W
                let cyPx = 0.5 * (y0 + y1) * H
                let bwPx = (x1 - x0) * W
                let bhPx = (y1 - y0) * H
                let sz = max(128.0, min(minDim, max(bwPx, bhPx)))
                let px0 = max(0.0, min(W - sz, cxPx - 0.5 * sz))
                let py0 = max(0.0, min(H - sz, cyPx - 0.5 * sz))

                // CIImage origin is bottom-left; translate crop to (0, 0) for clean CGImage extraction
                let rectCI = CGRect(x: px0, y: H - (py0 + sz), width: sz, height: sz)
                let cropped = fullCI
                    .cropped(to: rectCI)
                    .transformed(by: CGAffineTransform(translationX: -rectCI.origin.x, y: -rectCI.origin.y))
                if let cg = ciContext.createCGImage(cropped, from: CGRect(x: 0.0, y: 0.0, width: sz, height: sz)) {
                    let handler = VNImageRequestHandler(cgImage: cg, orientation: .up, options: [:])
                    try? handler.perform([req])
                    if let results = req.results, !results.isEmpty {
                        // Pick observation whose palm/wrist centroid is closest to target center (cxPx, cyPx)
                        var bestObs: VNHumanHandPoseObservation? = nil
                        var bestDist = Double.greatestFiniteMagnitude
                        for obs in results {
                            if let wr = try? obs.recognizedPoint(.wrist), wr.confidence > 0.05 {
                                let wx = px0 + Double(wr.location.x) * sz
                                let wy = py0 + (1.0 - Double(wr.location.y)) * sz
                                let d = hypot(wx - cxPx, wy - cyPx)
                                if d < bestDist {
                                    bestDist = d
                                    bestObs = obs
                                }
                            }
                        }
                        if let obs = bestObs ?? results.first {
                            for (k, jn) in jointKeys.enumerated() {
                                if let pt = try? obs.recognizedPoint(jn) {
                                    let fx = (px0 + Double(pt.location.x) * sz) / W
                                    let fy = (py0 + (1.0 - Double(pt.location.y)) * sz) / H
                                    handPts[k] = [fx, fy, Double(pt.confidence)]
                                }
                            }
                        }
                    }
                }
            }
            twoHands.append(handPts)
        }
    }
    framesOut.append(twoHands)
    idx += 1
}

let elapsed = Date().timeIntervalSince(t0)
let payload: [String: Any] = ["num_frames": idx, "seconds": elapsed, "hands": framesOut]
let outData = try JSONSerialization.data(withJSONObject: payload)
try outData.write(to: outURL)
print(String(format: "vision_hand_cropper(v2-sq): %d frames (%d hands) in %.2fs", idx, idx * 2, elapsed))
