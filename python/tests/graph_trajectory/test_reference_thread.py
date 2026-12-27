import pytest

from agentevals.graph_trajectory.llm import _format_inputs


def format_reference(**overrides):
    outputs = {"steps": [["actual"]], "results": [{"answer": "actual answer"}]}
    reference = {
        "steps": [["lookup"], ["respond"]],
        "results": [{"data": "evidence"}, {"answer": "expected answer"}],
        **overrides,
    }
    return _format_inputs([{"question": "actual question"}], outputs, reference)[1]


@pytest.mark.parametrize("fields", [{}, {"inputs": None}, {"inputs": []}])
def test_reference_without_embedded_inputs(fields):
    # Thread extraction returns inputs separately from the trajectory.
    reference = format_reference(**fields)
    assert reference.count("<trajectory>") == 2
    assert reference.index("lookup") < reference.index("respond")
    assert "evidence" in reference
    assert "expected answer" in reference
    assert "<input>" not in reference


def test_reference_preserves_its_own_inputs():
    reference = format_reference(inputs=[{"query": "first"}, {"query": "second"}])
    assert (
        reference.index("first") < reference.index("lookup") < reference.index("second")
    )
    assert "actual question" not in reference


@pytest.mark.parametrize("fields", [{"inputs": [{}]}, {"inputs": [], "results": [{}]}])
def test_incomplete_reference_is_not_truncated(fields):
    with pytest.raises(ValueError, match="reference"):
        format_reference(**fields)
