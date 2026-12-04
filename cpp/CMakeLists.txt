cmake_minimum_required(VERSION 3.10 FATAL_ERROR)
project(alley_speed_control CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
if (MSVC)
    add_compile_options(/utf-8)  # 한글 주석이 CP949로 해석되어 코드가 깨지는 것 방지
endif ()

# SDK 위치 (SDK 폴더가 다른 곳이면: cmake -DSCALA_SDK_DIR=... )
set(SCALA_SDK_DIR "${CMAKE_CURRENT_LIST_DIR}/../Valeo_Scala_C++_SDK/MSWin10__msvc19.0/MSWin10__msvc19.0"
    CACHE PATH "Valeo SCALA decoder SDK root (contains cmake/, include/, lib/)")

# 1) 라이다 없이 돌리는 테스트 (SDK 불필요)
add_executable(test_pipeline tests/test_pipeline.cpp)
target_include_directories(test_pipeline PRIVATE include)
enable_testing()
add_test(NAME pipeline COMMAND test_pipeline)

# 2) 라이다 수신 앱 (SDK 필요, SDK 라이브러리는 Release만 제공)
find_package(ScalaDecoderSdk QUIET PATHS "${SCALA_SDK_DIR}/cmake" NO_DEFAULT_PATH)
if (ScalaDecoderSdk_FOUND OR TARGET scala_decoder::scala_decoder_sdk)
    find_package(Threads REQUIRED)
    add_executable(alley_app src/alley_main.cpp)
    target_include_directories(alley_app PRIVATE include)
    target_link_libraries(alley_app PRIVATE Threads::Threads scala_decoder::scala_decoder_sdk)

    # 3) 라이다 원본 로그 오프라인 재생 (소켓 없이 SDK 디코더만 사용)
    add_executable(replay src/replay_main.cpp)
    target_include_directories(replay PRIVATE include)
    target_link_libraries(replay PRIVATE Threads::Threads scala_decoder::scala_decoder_sdk)

    # 4) 라이다 클러스터를 Python 실시간 융합(rt_live.py)에 넘기는 중계기
    add_executable(lidar_bridge src/lidar_bridge.cpp)
    target_include_directories(lidar_bridge PRIVATE include)
    target_link_libraries(lidar_bridge PRIVATE Threads::Threads scala_decoder::scala_decoder_sdk ws2_32)
else ()
    message(WARNING "ScalaDecoderSdk not found at ${SCALA_SDK_DIR} -> alley_app 건너뜀 (test_pipeline만 빌드)")
endif ()
