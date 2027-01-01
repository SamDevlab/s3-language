"""V12: generic IR strategy registry, including non-GF2 checked arithmetic."""
from dataclasses import replace
import pytest

from bootstrap.s3.pipeline import compile_source,OptimizationLevel
from labs.predictive.verified_strategy_registry import (
    StrategyCostObservation,StrategyRegistryError,
    discover_verified_candidates,select_verified_strategy,
)
from labs.predictive.verified_i64_progression import I64ProgressionCertificate


def module(body):
    src=f"export fn update(x: i64) -> i64:\n{body}\nexport fn main() -> i64:\n    return 0\n"
    return compile_source(src,optimization=OptimizationLevel.O0,predictive_exact=False).require_ordinary_artifacts()[0]


PROGRESS="    return x + 7\n"
CYCLIC="""    mut left: i64 = i64_or(i64_shl(x, 1), i64_shr(x, 7))
    mut right: i64 = i64_or(i64_shl(x, 7), i64_shr(x, 1))
    return i64_and(i64_xor(left, right), 255)
"""
NONCIRCULANT="    return i64_and(i64_xor(x, i64_shr(x, 3)), 255)\n"


def observed(c,latency,cold=0,proof=0):
    return StrategyCostObservation(
        source_ir_sha256=c.source_ir_sha256,
        candidate=c.name,
        time_samples_us=tuple(latency*(1+0.002*(i-3)) for i in range(7)),
        cold_build_ms=cold,proof_ms=proof,
        result_parity=True,same_host=True,same_workload=True,
    )


def test_registry_is_ir_driven_and_general_beyond_gf2():
    m=module(PROGRESS)
    candidates=discover_verified_candidates(m,"update")
    assert [c.name for c in candidates]==["BASELINE_S3_IR","I64_CHECKED_PROGRESSION"]
    exact=candidates[1].proof_object
    assert isinstance(exact,I64ProgressionCertificate)
    assert exact.delta==7
    assert exact.statistically_inferred is False


def test_gf2_cyclic_and_noncirculant_fallbacks():
    names=[c.name for c in discover_verified_candidates(module(CYCLIC),"update",gf2_width=8)]
    assert names==["BASELINE_S3_IR","GF2_GENERIC_MATRIX","GF2_CYCLIC_POLYNOMIAL"]
    names=[c.name for c in discover_verified_candidates(module(NONCIRCULANT),"update",gf2_width=8)]
    assert names==["BASELINE_S3_IR","GF2_GENERIC_MATRIX"]


def test_candidate_cost_accounts_for_proof_build_and_amortization():
    m=module(PROGRESS)
    base,fast=discover_verified_candidates(m,"update")
    costs={base.name:observed(base,50),
           fast.name:observed(fast,2,cold=15,proof=1)}
    single=select_verified_strategy(m,"update",(base,fast),costs,expected_calls=1)
    assert single.selected=="BASELINE_S3_IR"
    batch=select_verified_strategy(m,"update",(base,fast),costs,expected_calls=1000)
    assert batch.selected=="I64_CHECKED_PROGRESSION"
    assert batch.selected_total_us<batch.baseline_total_us
    assert not batch.production_compiler_changed


def test_cost_uncertainty_and_proof_failure_fall_back_or_raise():
    m=module(PROGRESS)
    base,fast=discover_verified_candidates(m,"update")
    no_cost=select_verified_strategy(
        m,"update",(base,fast),{base.name:observed(base,100)},expected_calls=1000,
    )
    assert no_cost.selected=="BASELINE_S3_IR"
    assert "MISSING_COST" in " ".join(no_cost.rejected)
    tampered=replace(fast,proof_id="0"*64)
    with pytest.raises(StrategyRegistryError):
        select_verified_strategy(
            m,"update",(base,tampered),
            {base.name:observed(base,50),fast.name:observed(fast,1)},
            expected_calls=1000,
        )
    changed=module("    return x + 9\n")
    with pytest.raises(StrategyRegistryError):
        select_verified_strategy(
            changed,"update",(base,fast),
            {base.name:observed(base,50)},expected_calls=1000,
        )


def test_cost_requires_parity_matching_samples_and_no_forged_speedups():
    m=module(PROGRESS)
    base,fast=discover_verified_candidates(m,"update")
    incomplete=replace(observed(fast,1),result_parity=False)
    decision=select_verified_strategy(
        m,"update",(base,fast),
        {base.name:observed(base,100),fast.name:incomplete},
        expected_calls=1000,
    )
    assert decision.selected=="BASELINE_S3_IR"
    inadequate=replace(observed(fast,1),time_samples_us=(1.0,2.0))
    decision=select_verified_strategy(
        m,"update",(base,fast),
        {base.name:observed(base,100),fast.name:inadequate},
        expected_calls=1000,
    )
    assert decision.selected=="BASELINE_S3_IR"
    with pytest.raises(StrategyRegistryError):
        select_verified_strategy(m,"update",(base,fast),{},expected_calls=0)
    with pytest.raises(StrategyRegistryError):
        select_verified_strategy(m,"update",(base,fast),{},expected_calls=True)
