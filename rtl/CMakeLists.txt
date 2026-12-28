add_library(EclipseDdrModel
  tb/common/ddr_model.cpp
)
target_include_directories(EclipseDdrModel PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/tb/common
  ${CMAKE_SOURCE_DIR}/runtime/include
)
target_link_libraries(EclipseDdrModel PUBLIC EclipseEasm)

add_executable(test_ddr_model tb/common/test_ddr_model.cpp)
target_link_libraries(test_ddr_model PRIVATE EclipseDdrModel)

find_program(VERILATOR_EXECUTABLE verilator)
find_program(YOSYS_EXECUTABLE yosys)

set(RTL_CHECK_CMDS COMMAND $<TARGET_FILE:test_ddr_model>)
if(VERILATOR_EXECUTABLE)
  list(APPEND RTL_CHECK_CMDS
    COMMAND ${VERILATOR_EXECUTABLE} --lint-only -Wall -Werror-LATCH
            -Werror-WIDTH -Werror-MULTIDRIVEN --assert
            ${CMAKE_CURRENT_SOURCE_DIR}/common/eclipse_pkg.sv
  )
endif()
if(YOSYS_EXECUTABLE)
  list(APPEND RTL_CHECK_CMDS
    COMMAND bash ${CMAKE_SOURCE_DIR}/scripts/yosys_check.sh eclipse_pkg_smoke
            ${CMAKE_CURRENT_SOURCE_DIR}/common/eclipse_pkg.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/common/eclipse_pkg_smoke.sv
  )
endif()

add_custom_target(check-rtl
  ${RTL_CHECK_CMDS}
  DEPENDS test_ddr_model
  USES_TERMINAL
)
