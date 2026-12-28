add_executable(test_easm_loader unit/test_easm_loader.cpp)
target_link_libraries(test_easm_loader PRIVATE EclipseEasm)

add_custom_target(check-easm
  COMMAND $<TARGET_FILE:test_easm_loader>
  DEPENDS test_easm_loader
  USES_TERMINAL
)

add_executable(test_v03_sim unit/test_v03_sim.cpp)
target_link_libraries(test_v03_sim PRIVATE EclipseRuntime)

add_custom_target(check-sim
  COMMAND $<TARGET_FILE:test_v03_sim>
  DEPENDS test_v03_sim
  USES_TERMINAL
)

add_executable(matmul_golden golden/matmul_golden.cpp)
target_link_libraries(matmul_golden PRIVATE EclipseRuntime)

find_program(PYTHON3_EXECUTABLE python3)

find_program(LLVM_LIT_EXECUTABLE NAMES lit lit.py)
if(NOT LLVM_LIT_EXECUTABLE)
  message(FATAL_ERROR "lit not found; install it with: pip3 install --user lit")
endif()

add_custom_target(check-eclipse
  COMMAND ${LLVM_LIT_EXECUTABLE} -sv ${CMAKE_CURRENT_SOURCE_DIR}/lit
  DEPENDS eclipse-opt matmul_golden
  USES_TERMINAL
)

add_custom_target(check-golden
  COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/golden/matmul_check.py
  COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/hazard_check.py
          ${CMAKE_CURRENT_SOURCE_DIR}/golden/golden.easm
  COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/golden/argmax_check.py
  COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/golden/attention_check.py
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/golden
  DEPENDS matmul_golden
  USES_TERMINAL
)

# e2e 精度测试：tools/accuracy_check.py 遍历 tests/e2e/ 的所有 case。
add_custom_target(check-accuracy
  COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/accuracy_check.py
  DEPENDS eclipse-opt eclipse-run
  USES_TERMINAL
)

# 分引擎的 cycle 报告（读 build/tests-data/*.easm，需要先跑过 check-accuracy）
add_custom_target(cycle-report
  COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/cycle_report.py
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  USES_TERMINAL
)

# H3.5 单层 attention 块（RMSNorm -> QKV 投影 -> RoPE -> GQA -> 输出投影 -> 残差）
# prefill 8 + decode 2 步，对拍 PyTorch fp16 参考
add_custom_target(check-layer-attn
  COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/layer_attn_check.py
  DEPENDS eclipse-opt eclipse-run
  USES_TERMINAL
)

# H3.5 单层 MLP 块（RMSNorm -> gate/up -> SILU -> 乘 -> down -> 残差）
add_custom_target(check-layer-mlp
  COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/layer_mlp_check.py
  DEPENDS eclipse-opt eclipse-run
  USES_TERMINAL
)

# H3.5 单层端到端：attention 块 + MLP 块（两个 kernel 顺序拼）
add_custom_target(check-layer
  COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/layer_check.py
  DEPENDS eclipse-opt eclipse-run
  USES_TERMINAL
)

# 阶段 1 单层融合：attention + MLP 合并成单个 .easm（prefill + decode1/2）
add_custom_target(check-layer-fused
  COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/layer_fused_check.py
  DEPENDS eclipse-opt eclipse-run
  USES_TERMINAL
)
