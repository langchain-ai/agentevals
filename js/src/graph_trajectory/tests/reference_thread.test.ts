import { expect, test, vi } from "vitest";
import { createGraphTrajectoryLLMAsJudge } from "../llm.js";
import type { GraphTrajectory } from "../../types.js";

const scorer = vi.hoisted(() => vi.fn(async () => true));
vi.mock("openevals/llm", () => ({
  _createLLMAsJudgeScorer: () => scorer,
}));

const evaluate = createGraphTrajectoryLLMAsJudge({});
const actual = {
  inputs: [{ question: "actual question" }],
  outputs: { steps: [["actual"]], results: [{ answer: "actual answer" }] },
};
const reference: GraphTrajectory = {
  steps: [["lookup"], ["respond"]],
  results: [{ data: "evidence" }, { answer: "expected answer" }],
};

test.each([reference, { ...reference, inputs: [] }])(
  "keeps all reference turns without embedded inputs",
  async (referenceOutputs) => {
    await evaluate({ ...actual, referenceOutputs });
    expect(scorer).toHaveBeenLastCalledWith(
      expect.objectContaining({
        referenceOutputs: expect.stringMatching(
          /lookup[\s\S]+evidence[\s\S]+respond[\s\S]+expected answer/
        ),
      })
    );
  }
);

test("preserves explicit reference inputs", async () => {
  await evaluate({
    ...actual,
    referenceOutputs: {
      ...reference,
      inputs: [{ q: "first" }, { q: "second" }],
    },
  });
  expect(scorer).toHaveBeenLastCalledWith(
    expect.objectContaining({
      referenceOutputs: expect.stringMatching(
        /first[\s\S]+lookup[\s\S]+second/
      ),
    })
  );
});

test.each([{ inputs: [{}] }, { results: [{}] }])(
  "rejects a misaligned reference instead of truncating it",
  async (fields) => {
    await expect(
      evaluate({ ...actual, referenceOutputs: { ...reference, ...fields } })
    ).rejects.toThrow(/reference/i);
  }
);
