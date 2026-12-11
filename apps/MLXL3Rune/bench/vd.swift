import Foundation
import CoreGraphics
// UI-RUNE-CMP-2. Build: swiftc -O -import-objc-header vd.h vd.swift -o vd
// vd: holds an invisible 1440×900 pt HiDPI display (60 Hz) until stdin closes or SIGTERM.
// Prints "id X Y W H" (global points) once the display is up.
let d = CGVirtualDisplayDescriptor()
d.queue = DispatchQueue.main
d.name = "UI bench (virtual)"
d.maxPixelsWide = 2880; d.maxPixelsHigh = 1800
d.sizeInMillimeters = CGSize(width: 330, height: 206)
d.productID = 0x1234; d.vendorID = 0x3456; d.serialNum = 0x0001
guard let display = CGVirtualDisplay(descriptor: d) else { print("error: no virtual display"); exit(1) }
let s = CGVirtualDisplaySettings()
s.hiDPI = 1
s.modes = [CGVirtualDisplayMode(width: 1440, height: 900, refreshRate: 60)]
guard display.apply(s) else { print("error: settings refused"); exit(1) }
let id = display.displayID
var bounds = CGRect.zero
for _ in 0..<100 { bounds = CGDisplayBounds(id); if bounds.width > 0 { break }; Thread.sleep(forTimeInterval: 0.05) }
print("id \(id) \(Int(bounds.minX)) \(Int(bounds.minY)) \(Int(bounds.width)) \(Int(bounds.height)) px \(CGDisplayPixelsWide(id))x\(CGDisplayPixelsHigh(id))")
fflush(stdout)
signal(SIGTERM) { _ in exit(0) }
DispatchQueue.global().async { while readLine() != nil {}; exit(0) }
withExtendedLifetime(display) { dispatchMain() }
