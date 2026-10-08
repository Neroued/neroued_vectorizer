add_executable(raster_to_svg raster_to_svg.cpp)
target_link_libraries(raster_to_svg PRIVATE neroued::vectorizer)
install(TARGETS raster_to_svg RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
