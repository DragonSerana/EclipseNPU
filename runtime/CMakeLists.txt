add_library(EclipseEasm
  lib/easm_loader.cpp
)
target_include_directories(EclipseEasm PUBLIC include)

add_library(EclipseRuntime
  lib/cmodel.cpp
  lib/cmodel_exec.cpp
  lib/cmodel_cycles.cpp
  lib/simulator.cpp
)

target_include_directories(EclipseRuntime PUBLIC include)
target_link_libraries(EclipseRuntime PUBLIC EclipseEasm)
