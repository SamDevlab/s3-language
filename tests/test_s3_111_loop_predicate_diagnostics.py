from __future__ import annotations

from bootstrap.s3.ir import IROpcode
from bootstrap.s3.pipeline import compile_source
from tools.s3_111_loop_predicate_diagnostics import (
    _condition_diagnostic,
    _definitions,
    analyze_workloads,
)


def test_real_world_loop_first_failed_induction_predicates_are_reported() -> None:
    report = analyze_workloads()
    loops = report["loops"]

    assert report["summary"] == {
        "loops": 5,
        "condition_recognized": 5,
        "induction_predicates_passed": 0,
        "unknown_vector_legality_retained": 5,
        "simd_authorized": False,
    }
    assert [loop["loop_header"] for loop in loops] == [
        "while_condition_32",
        "while_condition_29",
        "while_condition_62",
        "while_condition_59",
        "while_condition_68",
    ]
    assert [loop["first_induction_predicate_failure"] for loop in loops] == [
        "BACKEDGE_TAIL_DIFFERS_FROM_SELECTED_BODY",
        "BACKEDGE_TAIL_DIFFERS_FROM_SELECTED_BODY",
        "INDUCTION_STORE_COUNT_NOT_TWO",
        "BACKEDGE_TAIL_DIFFERS_FROM_SELECTED_BODY",
        "BACKEDGE_TAIL_DIFFERS_FROM_SELECTED_BODY",
    ]
    assert all(loop["condition_recognizer"] == "CONDITION_RECOGNIZED" for loop in loops)
    assert all(not loop["induction_recognized_by_analyzer"] for loop in loops)
    assert all(loop["vector_bounds_proofs_for_function"] == 0 for loop in loops)

    point_inner = loops[2]["induction_memory_census"]
    assert point_inner["store_count_function_wide"] == 4
    assert point_inner["store_count_in_loop"] == 1
    assert point_inner["store_count_in_preheader"] == 1
    assert point_inner["positive_constant_update_count_in_loop"] == 1

    raster_inner = loops[4]["induction_memory_census"]
    assert raster_inner["positive_constant_update_count_in_loop"] == 2


def test_o1_direct_relate_is_accepted_only_for_strict_less_than() -> None:
    # A <= loop must not borrow the proof intended for a strict < guard.
    for operator, relation_code, expected in (
        ("<", 2, "CONDITION_RECOGNIZED"),
        ("<=", 3, "HEADER_CONDITION_NOT_LESS_THAN_RELATE"),
    ):
        source = (
            "fn total(limit: i64) -> i64:\n"
            "    mut index: i64 = 0\n"
            f"    while index {operator} limit:\n"
            "        index = index + 1\n"
            "    return index\n"
            "fn main() -> i64:\n"
            "    return total(3)\n"
        )
        result = compile_source(source, optimization="O1")
        function = next(fn for fn in result.ir.functions if fn.name == "total")
        definitions = _definitions(function)
        header = next(
            block.name
            for block in function.blocks
            if block.name.startswith("while_condition_")
        )
        assert any(
            ins.opcode is IROpcode.RELATE and ins.immediate == relation_code
            for block in function.blocks
            for ins in block.instructions
        )
        assert _condition_diagnostic(function, header, definitions)[0] == expected
