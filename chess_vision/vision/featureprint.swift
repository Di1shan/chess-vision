// Chess Vision helper: describes images with Apple Vision's feature print.
//
// Runs as a long-lived process. Each line on stdin is a folder; the reply on stdout
// is one JSON line: a list with one vector (768 numbers) per PNG in that folder,
// in file-name order. Built on this Mac by chess_vision/vision/featureprint.py.
import Foundation
import Vision

func describe(_ url: URL) -> [Float] {
    let request = VNGenerateImageFeaturePrintRequest()
    let handler = VNImageRequestHandler(url: url)
    guard (try? handler.perform([request])) != nil,
          let fp = request.results?.first as? VNFeaturePrintObservation,
          fp.elementType == .float else { return [] }
    return fp.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self).prefix(fp.elementCount)) }
}

while let line = readLine() {
    let folder = URL(fileURLWithPath: line.trimmingCharacters(in: .whitespaces))
    let files = ((try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [])
        .filter { $0.pathExtension == "png" }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
    let vectors = files.map(describe)
    let data = (try? JSONSerialization.data(withJSONObject: vectors)) ?? Data("[]".utf8)
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data("\n".utf8))
}
