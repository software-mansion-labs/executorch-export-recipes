#import <UIKit/UIKit.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int run_benchmarks(const char*, const char*, int, int, float,
                   const std::vector<std::string>&, bool, bool);

@interface BenchmarkSceneDelegate : UIResponder <UIWindowSceneDelegate>
@property(strong, nonatomic) UIWindow* window;
@end

@implementation BenchmarkSceneDelegate

- (void)scene:(UIScene*)scene willConnectToSession:(UISceneSession*)session
      options:(UISceneConnectionOptions*)options {
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene*)scene];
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
            const bool releaseMethods = args.count > 5 && [args[5] isEqualToString:@"--release-methods"];
            const bool eagerLoadMethods = args.count > 5 && [args[5] isEqualToString:@"--eager-load-methods"];
            const NSUInteger firstCase = releaseMethods || eagerLoadMethods ? 6 : 5;
            if (args.count > firstCase) {
                cases.clear();
                for (NSUInteger i = firstCase; i < args.count; ++i) {
                    cases.emplace_back(args[i].UTF8String);
                }
            }
            std::printf("thermal_state_start=%ld\n", (long)NSProcessInfo.processInfo.thermalState);
            const int result = run_benchmarks(pte.fileSystemRepresentation, fixtures.fileSystemRepresentation,
                                             args[2].intValue, args[3].intValue, args[4].floatValue, cases,
                                             releaseMethods, eagerLoadMethods);
            std::printf("thermal_state_end=%ld result=%d\n", (long)NSProcessInfo.processInfo.thermalState, result);
            std::fflush(stdout);
        }
    });
}
@end

@interface BenchmarkAppDelegate : UIResponder <UIApplicationDelegate>
@end

@implementation BenchmarkAppDelegate
@end

int main(int argc, char** argv) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([BenchmarkAppDelegate class]));
    }
}
