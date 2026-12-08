add_subdirectory(Schedule)
add_subdirectory(VFFusion)

add_bishengir_dialect_library(BiShengIRAnalysis
  PARTIAL_SOURCES_INTENDED
  AgglomerationBlock.cpp
  DimensionAnalyzer.cpp
  DimensionMarker.cpp
  Initializer.cpp
  LaneUsageAnalysis.cpp
  LaneUsageInterfaces.cpp
  ProcessOperations.cpp

  DEPENDS
  MLIRLaneUsageInterfacesIncGen

  LINK_LIBS PUBLIC
  MLIRFuncDialect
  MLIRTensorDialect
  MLIRTensorUtils
)

# Standard-dialect lane-usage external models, kept out of BiShengIRAnalysis
# so a client that supplies only custom models need not link every model.
add_bishengir_dialect_library(BiShengIRLaneUsageModels
  PARTIAL_SOURCES_INTENDED
  LaneUsageModels.cpp

  DEPENDS
  MLIRLaneUsageInterfacesIncGen

  LINK_LIBS PUBLIC
  BiShengIRAnalysis
  MLIRArithDialect
  MLIRMathDialect
  MLIRVectorDialect
)
