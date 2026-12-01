include(FetchContent)
FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(googletest)

add_executable(test_vectorizer test_vectorizer.cpp)
target_link_libraries(test_vectorizer PRIVATE
    neroued::vectorizer
    GTest::gtest_main
    lunasvg::lunasvg
    opencv_core opencv_imgproc opencv_imgcodecs)
if(LCMS2_LIBRARY AND LCMS2_INCLUDE_DIR AND JPEG_FOUND)
    target_compile_definitions(test_vectorizer PRIVATE NV_TEST_LCMS2=1)
    target_include_directories(test_vectorizer PRIVATE ${LCMS2_INCLUDE_DIR})
    target_link_libraries(test_vectorizer PRIVATE ${LCMS2_LIBRARY} ZLIB::ZLIB)
endif()
add_test(NAME test_vectorizer COMMAND test_vectorizer)
