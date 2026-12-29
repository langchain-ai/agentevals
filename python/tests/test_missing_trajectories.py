import pytest

from agentevals.trajectory.match import (
    create_async_trajectory_match_evaluator,
    create_trajectory_match_evaluator,
)


@pytest.mark.parametrize("mode", ["strict", "unordered", "subset", "superset"])
@pytest.mark.parametrize("outputs, reference", [(None, []), ([], None), (None, None)])
@pytest.mark.asyncio
async def test_missing_trajectory_is_not_an_empty_trajectory(mode, outputs, reference):
    evaluate = create_trajectory_match_evaluator(trajectory_match_mode=mode)
    evaluate_async = create_async_trajectory_match_evaluator(trajectory_match_mode=mode)
    with pytest.raises(ValueError, match="both outputs and reference_outputs"):
        evaluate(outputs=outputs, reference_outputs=reference)
    with pytest.raises(ValueError, match="both outputs and reference_outputs"):
        await evaluate_async(outputs=outputs, reference_outputs=reference)


@pytest.mark.parametrize("mode", ["strict", "unordered", "subset", "superset"])
def test_explicitly_empty_trajectories_still_match(mode):
    evaluate = create_trajectory_match_evaluator(trajectory_match_mode=mode)
    assert evaluate(outputs=[], reference_outputs={"messages": []})["score"] is True
