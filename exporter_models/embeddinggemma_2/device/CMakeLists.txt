cmake_minimum_required(VERSION 3.28)
project(EmbeddingGemmaBenchmark LANGUAGES CXX)

set(ET_NATIVE "" CACHE PATH "third-party directory in the react-native-executorch package")
set(CMAKE_CXX_STANDARD 20)
set(ET_IOS_BACKENDS "Xnnpack" CACHE STRING "iOS delegates to link")
set(ET_BUNDLE_ID "org.pytorch.executorch.embeddinggemma2" CACHE STRING "iOS development bundle ID")

if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
  enable_language(OBJCXX)
  set(ET_IOS "${ET_NATIVE}/ios")
  set(ET_FRAMEWORK "${ET_IOS}/ExecutorchLib.xcframework/ios-arm64/ExecutorchLib.framework")
  add_executable(embedding_bench MACOSX_BUNDLE benchmark.cpp ios.mm)
  target_compile_definitions(embedding_bench PRIVATE EMBEDDINGGEMMA_IOS)
  target_compile_options(embedding_bench PRIVATE "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
  target_link_libraries(embedding_bench PRIVATE "${ET_FRAMEWORK}"
    "${ET_IOS}/libs/executorch/libthreadpool_ios.a"
    "-framework UIKit" "-framework Foundation" "-framework Metal"
    "-framework Accelerate" "-framework CoreML" "-framework CoreImage" sqlite3)
  foreach(backend IN LISTS ET_IOS_BACKENDS)
    set(library "${ET_IOS}/${backend}Backend.xcframework/ios-arm64/lib${backend}Backend.a")
    target_link_options(embedding_bench PRIVATE "LINKER:-force_load,${library}")
  endforeach()
  if("MLX" IN_LIST ET_IOS_BACKENDS)
    target_sources(embedding_bench PRIVATE "${ET_IOS}/libs/executorch/mlx.metallib")
    set_source_files_properties("${ET_IOS}/libs/executorch/mlx.metallib"
      PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
  endif()
  set_target_properties(embedding_bench PROPERTIES
    XCODE_EMBED_FRAMEWORKS "${ET_FRAMEWORK}"
    XCODE_EMBED_FRAMEWORKS_CODE_SIGN_ON_COPY YES
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist"
    XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "${ET_BUNDLE_ID}"
    XCODE_ATTRIBUTE_LD_RUNPATH_SEARCH_PATHS "@executable_path/Frameworks")
else()
  add_executable(embedding_bench benchmark.cpp)
  target_link_libraries(embedding_bench PRIVATE
    "${ET_NATIVE}/android/libs/executorch/${ANDROID_ABI}/libexecutorch.so" dl)
endif()
target_include_directories(embedding_bench PRIVATE "${ET_NATIVE}/include")
