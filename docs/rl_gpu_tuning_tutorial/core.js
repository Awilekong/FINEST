(function exposeCore(root, factory) {
    const api = factory();
    if (typeof module === "object" && module.exports) {
        module.exports = api;
    }
    root.RLTuningCore = api;
}(typeof globalThis !== "undefined" ? globalThis : window, function buildCore() {
    "use strict";

    const FORCEBENCH_DATA = [
        { envs: 256, minibatches: 4, globalBatch: 131072, success: 35.16, successes: 90, episodes: 256, timeSeconds: null },
        { envs: 256, minibatches: 16, globalBatch: 131072, success: 30.86, successes: 79, episodes: 256, timeSeconds: null },
        { envs: 128, minibatches: 16, globalBatch: 65536, success: 77.34, successes: 198, episodes: 256, timeSeconds: null },
        { envs: 96, minibatches: 16, globalBatch: 49152, success: 3.13, successes: 8, episodes: 256, timeSeconds: 214 },
        { envs: 64, minibatches: 16, globalBatch: 32768, success: 92.58, successes: 237, episodes: 256, timeSeconds: 321 },
    ];

    const RECIPE_PRESETS = {
        forcebench: {
            gpus: 4,
            envsPerGpu: 64,
            horizon: 128,
            minibatches: 16,
            epochs: 5,
            totalSteps: 30000000,
            collectMs: 260,
            learnMs: 90,
        },
        throughputTrap: {
            gpus: 4,
            envsPerGpu: 256,
            horizon: 128,
            minibatches: 16,
            epochs: 5,
            totalSteps: 30000000,
            collectMs: 285,
            learnMs: 125,
        },
        singleGpu: {
            gpus: 1,
            envsPerGpu: 64,
            horizon: 128,
            minibatches: 16,
            epochs: 5,
            totalSteps: 30000000,
            collectMs: 260,
            learnMs: 75,
        },
    };

    function finitePositive(value, fallback) {
        const number = Number(value);
        return Number.isFinite(number) && number > 0 ? number : fallback;
    }

    function calculateRecipe(input) {
        const gpus = Math.max(1, Math.round(finitePositive(input.gpus, 1)));
        const envsPerGpu = Math.max(1, Math.round(finitePositive(input.envsPerGpu, 1)));
        const horizon = Math.max(1, Math.round(finitePositive(input.horizon, 1)));
        const minibatches = Math.max(1, Math.round(finitePositive(input.minibatches, 1)));
        const epochs = Math.max(1, Math.round(finitePositive(input.epochs, 1)));
        const totalSteps = Math.max(1, Math.round(finitePositive(input.totalSteps, 1)));
        const collectMs = finitePositive(input.collectMs, 1);
        const learnMs = finitePositive(input.learnMs, 1);

        const localBatch = envsPerGpu * horizon;
        const globalBatch = gpus * localBatch;
        const effectiveMinibatch = globalBatch / minibatches;
        const trajectoriesPerRankMinibatch = envsPerGpu / minibatches;
        const optimizerStepsPerUpdate = minibatches * epochs;
        const updates = Math.ceil(totalSteps / globalBatch);
        const plannedSteps = updates * globalBatch;
        const updateMs = collectMs + learnMs;
        const endToEndFps = globalBatch / (updateMs / 1000);
        const estimatedMinutes = plannedSteps / endToEndFps / 60;
        const warnings = [];

        if (envsPerGpu % minibatches !== 0) {
            warnings.push({ level: "bad", text: "E 不能被 K 整除：recurrent minibatch 无法等量按完整轨迹切分。" });
        } else if (trajectoriesPerRankMinibatch < 4) {
            warnings.push({ level: "bad", text: `每卡每个 minibatch 只有 ${trajectoriesPerRankMinibatch} 条轨迹；对大 LSTM 通常统计太弱，也难吃满 GPU。` });
        } else if (trajectoriesPerRankMinibatch < 8) {
            warnings.push({ level: "good", text: `每卡每个 minibatch 有 ${trajectoriesPerRankMinibatch} 条完整轨迹：可作为 recurrent PPO 的受控起点。` });
        } else {
            warnings.push({ level: "good", text: `每卡每个 minibatch 有 ${trajectoriesPerRankMinibatch} 条完整轨迹；仍需用 KL 与收敛曲线验证统计效率。` });
        }
        if (globalBatch >= 131072) {
            warnings.push({ level: "bad", text: `全局 rollout 达 ${globalBatch.toLocaleString("zh-CN")}：固定步数下策略刷新明显变少，必须专门验证样本效率。` });
        } else if (globalBatch > 65536) {
            warnings.push({ level: "warn", text: "全局 rollout 较大；吞吐可能很好，但请与更小 B 做同预算 time-to-threshold 对照。" });
        }
        if (epochs >= 10) {
            warnings.push({ level: "warn", text: "同一批 on-policy 数据被复用很多次；关注 KL、clip fraction 和后几个 epoch 的收益。" });
        }
        if (horizon < 64) {
            warnings.push({ level: "warn", text: "H 较短。长时序、稀疏 reward 或 RNN 任务需确认 GAE 与上下文没有被破坏。" });
        }

        return {
            gpus,
            envsPerGpu,
            horizon,
            minibatches,
            epochs,
            totalSteps,
            collectMs,
            learnMs,
            localBatch,
            globalBatch,
            effectiveMinibatch,
            trajectoriesPerRankMinibatch,
            optimizerStepsPerUpdate,
            updates,
            plannedSteps,
            updateMs,
            endToEndFps,
            estimatedMinutes,
            warnings,
        };
    }

    function ppoObjective(ratio, advantage, epsilon) {
        const clippedRatio = Math.min(1 + epsilon, Math.max(1 - epsilon, ratio));
        const raw = ratio * advantage;
        const clippedCandidate = clippedRatio * advantage;
        return {
            raw,
            clippedCandidate,
            objective: Math.min(raw, clippedCandidate),
            clipped: Math.abs(raw - Math.min(raw, clippedCandidate)) > 1e-12,
        };
    }

    function scalingSeries(options) {
        const mode = ["weak", "strong", "hybrid"].includes(options.mode) ? options.mode : "weak";
        const baseEnvs = finitePositive(options.baseEnvs, 64);
        const communication = Math.max(0, Number(options.communication) || 0) / 100;
        const samplePenalty = Math.max(0, Number(options.samplePenalty) || 0);
        const gpuCounts = [1, 2, 4, 8, 16];

        return gpuCounts.map((gpus) => {
            let totalEnvs;
            if (mode === "strong") {
                totalEnvs = baseEnvs;
            } else if (mode === "hybrid") {
                totalEnvs = baseEnvs * Math.sqrt(gpus);
            } else {
                totalEnvs = baseEnvs * gpus;
            }
            const envsPerGpu = totalEnvs / gpus;
            const occupancy = Math.min(1, Math.pow(envsPerGpu / baseEnvs, 0.55));
            const commEfficiency = 1 / (1 + communication * Math.log2(gpus));
            const throughput = gpus * occupancy * commEfficiency;
            const batchRatio = totalEnvs / baseEnvs;
            const samplesToQuality = Math.pow(batchRatio, samplePenalty);
            const timeToQuality = samplesToQuality / throughput;
            return { gpus, totalEnvs, envsPerGpu, occupancy, throughput, samplesToQuality, timeToQuality };
        });
    }

    function nearestDivisorAtLeast(value, divisor, maximum) {
        const safeDivisor = Math.max(1, Math.round(divisor));
        if (maximum < safeDivisor) {
            return Math.max(1, Math.round(maximum));
        }
        const largestValid = Math.max(safeDivisor, Math.floor(maximum / safeDivisor) * safeDivisor);
        const rounded = Math.max(safeDivisor, Math.round(value / safeDivisor) * safeDivisor);
        return Math.min(largestValid, rounded);
    }

    function recommendMachinePlan(input) {
        const gpus = Math.max(1, Math.round(finitePositive(input.gpus, 1)));
        const memoryGb = finitePositive(input.memoryGb, 24);
        const capacity = Math.max(1, Math.round(finitePositive(input.capacity, 64)));
        const baselineBatch = finitePositive(input.baselineBatch, 32768);
        const horizon = Math.max(1, Math.round(finitePositive(input.horizon, 128)));
        const targetMinibatch = finitePositive(input.targetMinibatch, 2048);
        const recurrent = input.recurrent !== false && input.recurrent !== "false";
        const interconnect = ["fast", "pcie", "network"].includes(input.interconnect) ? input.interconnect : "pcie";
        const baselineEnvsPerGpu = baselineBatch / (gpus * horizon);
        const multipliers = [0.5, 1, 1.5, 2];
        const candidates = [];

        multipliers.forEach((multiplier) => {
            const envs = nearestDivisorAtLeast(baselineEnvsPerGpu * multiplier, recurrent ? 8 : 1, capacity);
            if (!candidates.some((candidate) => candidate.envsPerGpu === envs)) {
                const globalBatch = gpus * envs * horizon;
                const targetK = Math.max(1, Math.round(globalBatch / targetMinibatch));
                let candidateMinibatches = targetK;
                if (recurrent) {
                    const validDivisors = [];
                    for (let divisor = 1; divisor <= Math.max(1, Math.floor(envs / 4)); divisor += 1) {
                        if (envs % divisor === 0) {
                            validDivisors.push(divisor);
                        }
                    }
                    candidateMinibatches = validDivisors.reduce((best, divisor) => (
                        Math.abs(divisor - targetK) < Math.abs(best - targetK) ? divisor : best
                    ), validDivisors[0] || 1);
                }
                candidates.push({
                    envsPerGpu: envs,
                    globalBatch,
                    minibatches: candidateMinibatches,
                    effectiveMinibatch: globalBatch / candidateMinibatches,
                    trajectoriesPerRankMinibatch: envs / candidateMinibatches,
                    batchRatio: globalBatch / baselineBatch,
                });
            }
        });

        const baselineCandidate = candidates.reduce((best, candidate) => (
            Math.abs(candidate.batchRatio - 1) < Math.abs(best.batchRatio - 1) ? candidate : best
        ), candidates[0]);
        const minibatches = baselineCandidate.minibatches;

        const notes = [
            `先在单卡以 E=${candidates[0].envsPerGpu}、中间候选和容量上限 E=${capacity} 跑完整 rollout + update probe。`,
            "对候选执行相同步数的固定 evaluator screening，同时记录 collect / learn / communication；不要用 FPS 直接淘汰较小 B。",
            recurrent
                ? `Recurrent 任务先固定 H=${horizon}；表中为每个 E 配了可整除的 K，并保留至少 4 条轨迹/rank/minibatch。不要为凑吞吐先缩短时间上下文。`
                : "Feed-forward 任务的 minibatch 切分更自由，但 global rollout 导致的策略刷新问题仍然存在。",
            interconnect === "network"
                ? "跨节点网络下先测 all-reduce 占比；若通信成为主导，减少 K/P 的通信次数或扩大每步计算，但每项都要重新做收敛对照。"
                : interconnect === "pcie"
                    ? "PCIe 下监控每个 minibatch 的同步开销；K 很大时通信次数可能侵蚀扩展效率。"
                    : "高速互联降低通信代价，但不会消除 global batch 对样本效率的影响。",
            `显存 ${memoryGb} GB 只决定容量空间，不决定样本高效点；最终选择最短可信 time-to-quality 的 Pareto winner。`,
        ];

        return { gpus, memoryGb, capacity, baselineBatch, horizon, targetMinibatch, recurrent, interconnect, minibatches, candidates, notes };
    }

    function formatPlan(plan) {
        const candidateLines = plan.candidates.map((candidate) => (
            `- E=${candidate.envsPerGpu}/GPU, K=${candidate.minibatches}, B=${Math.round(candidate.globalBatch)}, M≈${Math.round(candidate.effectiveMinibatch)}, trajectories/rank/MB=${candidate.trajectoriesPerRankMinibatch.toFixed(1)}, B/B_ref=${candidate.batchRatio.toFixed(2)}`
        ));
        return [
            `GPU 并行 PPO 第一轮实验计划 (${plan.gpus} GPU)`,
            `固定 H=${plan.horizon}，参考配方 K=${plan.minibatches}，参考 B=${Math.round(plan.baselineBatch)}`,
            "候选：",
            ...candidateLines,
            "检查：",
            ...plan.notes.map((note) => `- ${note}`),
        ].join("\n");
    }

    return {
        FORCEBENCH_DATA,
        RECIPE_PRESETS,
        calculateRecipe,
        ppoObjective,
        scalingSeries,
        recommendMachinePlan,
        formatPlan,
    };
}));
