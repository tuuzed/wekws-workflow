cmake_minimum_required(VERSION 3.22.1)

project(haibingtech_kws)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Run export/download_ort_mobile.sh once before building with Gradle.
set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/onnxruntime"
    CACHE PATH "Root of downloaded ONNX Runtime Mobile headers and libraries")

if(NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR
        "ONNX Runtime Mobile headers not found at ${ORT_ROOT}/include. "
        "Run: bash export/download_ort_mobile.sh")
endif()

add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION "${ORT_ROOT}/lib/${ANDROID_ABI}/libonnxruntime.so")

set(DEPLOY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.."
    CACHE PATH "Root of the deploy directory")
set(SHARED_ROOT "${DEPLOY_ROOT}/shared"
    CACHE PATH "Root of the shared C/C++ engine")

set(KWS_SHARED_SOURCES
    ${SHARED_ROOT}/src/kws/util/json.cc
    ${SHARED_ROOT}/src/kws/runtime/runtime_config.cc
    ${SHARED_ROOT}/src/kws/decoder/ctc_beam_search.cc
    ${SHARED_ROOT}/src/kws/frontend/fft.cc
    ${SHARED_ROOT}/src/kws/frontend/fbank.cc
    ${SHARED_ROOT}/src/kws/frontend/feature_pipeline.cc
    ${SHARED_ROOT}/src/kws/engine/kws_engine.cc)

add_library(kws SHARED
    jni/jni_bridge.cc
    ${KWS_SHARED_SOURCES})

target_include_directories(kws PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${SHARED_ROOT}/include"
    "${ORT_ROOT}/include")

target_link_libraries(kws
    onnxruntime
    android
    log)
