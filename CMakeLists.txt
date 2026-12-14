cmake_minimum_required(VERSION 3.20)
project(lob_rl_market_maker LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# The engine is a static library linked into a shared Python module, so it
# must be compiled as position-independent code.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(LOBRL_BUILD_PYTHON "Build the Python extension module" ON)
option(LOBRL_BUILD_TESTS "Build the C++ simulator tests" OFF)

# --- The matching engine, pinned to an exact commit -------------------------
include(FetchContent)
set(OB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(OB_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(OB_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  orderbook_engine
  GIT_REPOSITORY https://github.com/thedgarg31/orderbook-engine.git
  GIT_TAG 0d7382dcb14d61c889c4cd996564876502cd066d)
FetchContent_MakeAvailable(orderbook_engine)

if(MSVC)
  set(LOBRL_WARNINGS /W4 /permissive-)
else()
  set(LOBRL_WARNINGS -Wall -Wextra -Wpedantic -Wshadow)
endif()

add_library(market_sim STATIC cpp/market_sim.cpp)
target_include_directories(market_sim PUBLIC cpp)
target_link_libraries(market_sim PUBLIC orderbook)
target_compile_options(market_sim PRIVATE ${LOBRL_WARNINGS})

if(LOBRL_BUILD_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core cpp/bindings.cpp)
  target_link_libraries(_core PRIVATE market_sim)
  install(TARGETS _core DESTINATION lobrl)
endif()

if(LOBRL_BUILD_TESTS)
  enable_testing()
  add_executable(test_market_sim cpp/test_market_sim.cpp)
  target_link_libraries(test_market_sim PRIVATE market_sim)
  target_compile_options(test_market_sim PRIVATE ${LOBRL_WARNINGS})
  add_test(NAME market_sim COMMAND test_market_sim)
endif()
