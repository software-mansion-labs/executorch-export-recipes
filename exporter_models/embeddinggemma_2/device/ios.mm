#import <UIKit/UIKit.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int run_benchmarks(const char*, const char*, int, int, float,
                   const std::vector<std::string>&);

@interface BenchmarkAppDelegate : UIResponder <UIApplicationDelegate>
@property(strong, nonatomic) UIWindow* window;
@end

@implementation BenchmarkAppDelegate

- (BOOL)application:(UIApplication*)application didFinishLaunchingWithOptions:(NSDictionary*)options {
    self.window = [[UIWindow alloc] initWithFrame:UIScreen.mainScreen.bounds];
    self.window.rootViewController = [[UIViewController alloc] init];
    self.window.rootViewController.view.backgroundColor = UIColor.systemBackgroundColor;
    [self.window makeKeyAndVisible];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            NSArray<NSString*>* args = NSProcessInfo.processInfo.arguments;
            if (args.count < 5) {
                std::fprintf(stderr, "Expected model filename, warmups, runs and tolerance\n");
                return;
            }
            NSURL* docs = [NSFileManager.defaultManager URLsForDirectory:NSDocumentDirectory
                                                                inDomains:NSUserDomainMask].firstObject;
            NSURL* pte = [docs URLByAppendingPathComponent:args[1]];
            NSURL* fixtures = [docs URLByAppendingPathComponent:@"fixtures"];
            std::vector<std::string> cases{"text", "code", "image", "audio", "video", "mixed", "min", "max"};
            if (args.count > 5) {
                cases.clear();
                for (NSUInteger i = 5; i < args.count; ++i) {
                    cases.emplace_back(args[i].UTF8String);
                }
            }
            std::printf("thermal_state_start=%ld\n", (long)NSProcessInfo.processInfo.thermalState);
            const int result = run_benchmarks(pte.fileSystemRepresentation, fixtures.fileSystemRepresentation,
                                             args[2].intValue, args[3].intValue, args[4].floatValue, cases);
            std::printf("thermal_state_end=%ld result=%d\n", (long)NSProcessInfo.processInfo.thermalState, result);
            std::fflush(stdout);
        }
    });
    return YES;
}
@end

int main(int argc, char** argv) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([BenchmarkAppDelegate class]));
    }
}
