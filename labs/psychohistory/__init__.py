"""S3 Collective Dynamics & Statistical Predictability Engine V1 (V5.5)."""

from __future__ import annotations

from labs.psychohistory.dynamics import (
    CollectiveSimConfig,
    SimulationTrajectory,
    benchmark_checkpoint_compression,
    run_collective_simulation,
    run_ensemble_simulations,
)
from labs.psychohistory.native_runner import (
    BackendArtifacts,
    build_glauber_lut,
    compile_native_backends,
    step_curie_weiss_c,
    step_independent_c,
    step_ring_k4_c,
)
from labs.psychohistory.predictor import (
    ForecastEvaluation,
    ModelComparisonReport,
    evaluate_forecasters,
)
from labs.psychohistory.unknown_dynamics import (
    HypothesisResult,
    StrategyDecision,
    UnknownDynamicsAssessment,
    classify_and_route_unknown_series,
    evaluate_hypotheses_h1_to_h6,
)

__all__ = [
    "BackendArtifacts",
    "CollectiveSimConfig",
    "ForecastEvaluation",
    "HypothesisResult",
    "ModelComparisonReport",
    "SimulationTrajectory",
    "StrategyDecision",
    "UnknownDynamicsAssessment",
    "benchmark_checkpoint_compression",
    "build_glauber_lut",
    "classify_and_route_unknown_series",
    "compile_native_backends",
    "evaluate_forecasters",
    "evaluate_hypotheses_h1_to_h6",
    "run_collective_simulation",
    "run_ensemble_simulations",
    "step_curie_weiss_c",
    "step_independent_c",
    "step_ring_k4_c",
]
