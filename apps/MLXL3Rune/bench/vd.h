#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
// Private CoreGraphics classes (macOS 11+), as used by DeskPad and similar tools.
@interface CGVirtualDisplayDescriptor : NSObject
@property (retain, nullable) dispatch_queue_t queue;
@property (retain, nullable) NSString *name;
@property unsigned int maxPixelsWide;
@property unsigned int maxPixelsHigh;
@property CGSize sizeInMillimeters;
@property unsigned int productID;
@property unsigned int vendorID;
@property unsigned int serialNum;
@property (copy, nullable) void (^terminationHandler)(id _Nullable, id _Nullable);
@end
@interface CGVirtualDisplayMode : NSObject
- (nonnull instancetype)initWithWidth:(unsigned int)width height:(unsigned int)height refreshRate:(double)refreshRate;
@end
@interface CGVirtualDisplaySettings : NSObject
@property (retain, nullable) NSArray<CGVirtualDisplayMode *> *modes;
@property unsigned int hiDPI;
@end
@interface CGVirtualDisplay : NSObject
- (nullable instancetype)initWithDescriptor:(nonnull CGVirtualDisplayDescriptor *)descriptor;
- (BOOL)applySettings:(nonnull CGVirtualDisplaySettings *)settings;
@property (readonly) unsigned int displayID;
@end
