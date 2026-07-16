"use strict";

const assert = require("node:assert/strict");
const core = require("./core.js");

const recipe = core.calculateRecipe(core.RECIPE_PRESETS.forcebench);
assert.deepEqual(
    {
        globalBatch: recipe.globalBatch,
        effectiveMinibatch: recipe.effectiveMinibatch,
        optimizerStepsPerUpdate: recipe.optimizerStepsPerUpdate,
        updates: recipe.updates,
    },
    {
        globalBatch: 32768,
        effectiveMinibatch: 2048,
        optimizerStepsPerUpdate: 80,
        updates: 916,
    },
);

assert.equal(core.ppoObjective(1.4, 1.0, 0.2).objective, 1.2);
assert.equal(core.ppoObjective(0.6, -1.0, 0.2).objective, -0.8);

const plan = core.recommendMachinePlan({
    gpus: 4,
    memoryGb: 80,
    capacity: 256,
    baselineBatch: 32768,
    horizon: 128,
    targetMinibatch: 2048,
    recurrent: true,
    interconnect: "fast",
});
assert.deepEqual(
    plan.candidates.map((candidate) => [
        candidate.envsPerGpu,
        candidate.minibatches,
        candidate.effectiveMinibatch,
        candidate.trajectoriesPerRankMinibatch,
    ]),
    [
        [32, 8, 2048, 4],
        [64, 16, 2048, 4],
        [96, 24, 2048, 4],
        [128, 32, 2048, 4],
    ],
);

console.log("RL GPU tutorial core checks passed");
