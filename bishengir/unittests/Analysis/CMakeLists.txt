add_bishengir_unittest(BiShengIRAgglomerationBlockTests
  PARTIAL_SOURCES_INTENDED
  AgglomerationBlockTest.cpp
)

add_bishengir_unittest(BiShengIRLaneUsageAnalysisTests
  PARTIAL_SOURCES_INTENDED
  LaneUsageAnalysisTest.cpp
)

target_link_libraries(BiShengIRLaneUsageAnalysisTests PRIVATE
  BiShengIRAnalysis
  BiShengIRLaneUsageModels
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRIR
  MLIRMathDialect
  MLIRParser
  MLIRPass
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRVectorDialect
)

# The default bishengir link flags use lld-only options; keep this target
# linkable when the test binary is built directly from CMake.
target_link_options(BiShengIRLaneUsageAnalysisTests PRIVATE -fuse-ld=lld)

if(TARGET check-bishengir)
  add_dependencies(check-bishengir run-BiShengIRLaneUsageAnalysisTests)
endif()

target_link_libraries(BiShengIRAgglomerationBlockTests PRIVATE
  BiShengIRAnalysis
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRParser
  MLIRSCFDialect
)

# The default bishengir link flags use lld-only options; keep this target
# linkable when the test binary is built directly from CMake.
target_link_options(BiShengIRAgglomerationBlockTests PRIVATE -fuse-ld=lld)

if(TARGET check-bishengir)
  add_dependencies(check-bishengir run-BiShengIRAgglomerationBlockTests)
endif()
