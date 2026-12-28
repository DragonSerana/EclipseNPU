# tools/：可复用的测试工具与 .easm -> simulator 驱动器。
add_executable(eclipse-run eclipse-run.cpp)
target_link_libraries(eclipse-run PRIVATE EclipseRuntime)

# -O3 版模拟器驱动（给 24 层 Qwen2.5-0.5B 端到端对拍用，不影响默认 debug 构建）。
add_executable(eclipse-run-o3
  eclipse-run.cpp
  ${CMAKE_SOURCE_DIR}/runtime/lib/cmodel.cpp
  ${CMAKE_SOURCE_DIR}/runtime/lib/cmodel_exec.cpp
  ${CMAKE_SOURCE_DIR}/runtime/lib/cmodel_cycles.cpp
  ${CMAKE_SOURCE_DIR}/runtime/lib/easm_loader.cpp
  ${CMAKE_SOURCE_DIR}/runtime/lib/simulator.cpp
)
target_include_directories(eclipse-run-o3 PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/runtime/include)
target_compile_options(eclipse-run-o3 PRIVATE -O3)
