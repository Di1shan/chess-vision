import SwiftUI
import UIKit

/// Hosts the toolkit's UIKit preview of the simulated glasses display.
struct MockPreview: UIViewRepresentable {
    let view: UIView
    func makeUIView(context: Context) -> UIView { view }
    func updateUIView(_ uiView: UIView, context: Context) {}
}

/// A short status card for the lens ("Taking photo…"), drawn for the additive
/// display: black background (shows as see-through), bright text.
enum LensMessage {
    static func image(title: String, detail: String) -> UIImage {
        let size = CGSize(width: 600, height: 600)
        return UIGraphicsImageRenderer(size: size).image { ctx in
            UIColor.black.setFill()
            ctx.fill(CGRect(origin: .zero, size: size))
            // Camera symbol above the text.
            let config = UIImage.SymbolConfiguration(pointSize: 90, weight: .regular)
            if let icon = UIImage(systemName: "camera", withConfiguration: config)?
                .withTintColor(UIColor(red: 0.36, green: 0.78, blue: 1, alpha: 1), renderingMode: .alwaysOriginal) {
                icon.draw(at: CGPoint(x: (size.width - icon.size.width) / 2, y: 150))
            }
            let centred = NSMutableParagraphStyle()
            centred.alignment = .center
            (title as NSString).draw(in: CGRect(x: 30, y: 300, width: 540, height: 80), withAttributes: [
                .font: UIFont.systemFont(ofSize: 54, weight: .semibold),
                .foregroundColor: UIColor.white,
                .paragraphStyle: centred,
            ])
            (detail as NSString).draw(in: CGRect(x: 30, y: 390, width: 540, height: 120), withAttributes: [
                .font: UIFont.systemFont(ofSize: 30),
                .foregroundColor: UIColor(white: 0.75, alpha: 1),
                .paragraphStyle: centred,
            ])
        }
    }
}

/// A simple image to check the glasses display without the Mac.
enum TestPattern {
    static func image() -> UIImage {
        let size = CGSize(width: 600, height: 600)
        return UIGraphicsImageRenderer(size: size).image { ctx in
            UIColor.black.setFill()
            ctx.fill(CGRect(origin: .zero, size: size))
            let cell: CGFloat = 100
            for r in 0..<3 {
                for c in 0..<3 {
                    let rect = CGRect(x: 150 + CGFloat(c) * cell, y: 200 + CGFloat(r) * cell, width: cell, height: cell)
                    UIColor.white.withAlphaComponent((r + c) % 2 == 0 ? 0.14 : 0.04).setFill()
                    ctx.fill(rect)
                    UIColor.white.withAlphaComponent(0.25).setStroke()
                    ctx.stroke(rect)
                }
            }
            let title = "Chess Vision" as NSString
            title.draw(at: CGPoint(x: 40, y: 40), withAttributes: [
                .font: UIFont.systemFont(ofSize: 52, weight: .semibold), .foregroundColor: UIColor.white,
            ])
            let line = "Display test \u{2713}  \(Date().formatted(date: .omitted, time: .standard))" as NSString
            line.draw(at: CGPoint(x: 42, y: 112), withAttributes: [
                .font: UIFont.systemFont(ofSize: 26), .foregroundColor: UIColor(red: 0.62, green: 0.91, blue: 1, alpha: 1),
            ])
            let arrow = UIBezierPath()
            arrow.move(to: CGPoint(x: 200, y: 450))
            arrow.addLine(to: CGPoint(x: 380, y: 270))
            arrow.lineWidth = 12
            arrow.lineCapStyle = .round
            UIColor(red: 1, green: 0.83, blue: 0.3, alpha: 1).setStroke()
            arrow.stroke()
        }
    }
}
