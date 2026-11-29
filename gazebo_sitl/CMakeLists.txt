cmake_minimum_required(VERSION 3.16)
project(ijrr_spatial_aero_wind_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 REQUIRED)
find_package(gz-sim8 QUIET)
if(NOT gz-sim8_FOUND)
  find_package(gz-sim7 REQUIRED)
  set(GZ_SIM_VER 7)
else()
  set(GZ_SIM_VER 8)
endif()
find_package(gz-plugin2 REQUIRED COMPONENTS register)
find_package(gz-transport13 QUIET)
if(NOT gz-transport13_FOUND)
  find_package(gz-transport12 REQUIRED)
  set(GZ_TRANS_VER 12)
else()
  set(GZ_TRANS_VER 13)
endif()

add_library(SpatialAeroWindPlugin SHARED spatial_aero_wind_plugin.cpp)
target_link_libraries(SpatialAeroWindPlugin
  PRIVATE
    Eigen3::Eigen
    gz-sim${GZ_SIM_VER}::gz-sim${GZ_SIM_VER}
    gz-plugin2::register
    gz-transport${GZ_TRANS_VER}::gz-transport${GZ_TRANS_VER}
)
