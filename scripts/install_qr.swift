// Makes the QR code that installs a web app on Meta Ray-Ban Display glasses.
// Meta's install link: fb-viewapp://web_app_deep_link?appName=<name>&appUrl=<https url>
//   xcrun swift scripts/install_qr.swift "Chess Vision" https://example.ts.net/secret/ out.png
import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers

let args = CommandLine.arguments
guard args.count == 4 else {
    print("usage: install_qr.swift <app name> <https url> <out.png>")
    exit(1)
}
var allowed = CharacterSet.alphanumerics
allowed.insert(charactersIn: "-._~")
let name = args[1].addingPercentEncoding(withAllowedCharacters: allowed)!
let url = args[2].addingPercentEncoding(withAllowedCharacters: allowed)!
let link = "fb-viewapp://web_app_deep_link?appName=\(name)&appUrl=\(url)"

let filter = CIFilter(name: "CIQRCodeGenerator")!
filter.setValue(Data(link.utf8), forKey: "inputMessage")
filter.setValue("M", forKey: "inputCorrectionLevel")
let code = filter.outputImage!.transformed(by: CGAffineTransform(scaleX: 12, y: 12))
let context = CIContext()
let image = context.createCGImage(code, from: code.extent)!
let out = URL(fileURLWithPath: args[3])
let dest = CGImageDestinationCreateWithURL(out as CFURL, UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(dest, image, nil)
CGImageDestinationFinalize(dest)
print(link)
