# Copyright (c) Facebook, Inc. and its affiliates.
from ..structures.chart import DensePoseChartPredictorOutput
from ..structures.cse import DensePoseEmbeddingPredictorOutput
from . import hflip, to_chart_result, to_mask

to_mask.ToMaskConverter.register(
    DensePoseChartPredictorOutput, to_mask.predictor_output_with_fine_and_coarse_segm_to_mask
)
to_mask.ToMaskConverter.register(
    DensePoseEmbeddingPredictorOutput, to_mask.predictor_output_with_coarse_segm_to_mask
)
to_chart_result.ToChartResultConverter.register(
    DensePoseChartPredictorOutput, to_chart_result.densepose_chart_predictor_output_to_result
)
to_chart_result.ToChartResultConverterWithConfidences.register(
    DensePoseChartPredictorOutput,
    to_chart_result.densepose_chart_predictor_output_to_result_with_confidences,
)
hflip.HFlipConverter.register(
    DensePoseChartPredictorOutput, hflip.densepose_chart_predictor_output_hflip
)
