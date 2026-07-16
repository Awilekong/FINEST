(function initializeTutorial() {
    "use strict";

    const core = window.RLTuningCore;
    if (!core) {
        throw new Error("RLTuningCore 未加载");
    }

    const $ = (selector, scope = document) => scope.querySelector(selector);
    const $$ = (selector, scope = document) => Array.from(scope.querySelectorAll(selector));
    const numberFormatter = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 2 });
    const integerFormatter = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 0 });
    const STORAGE_KEY = "forcebench-rl-gpu-tutorial-v1";
    const state = loadState();
    let toastTimer = null;
    let latestMachinePlan = null;

    function loadState() {
        try {
            const parsed = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
            return {
                completed: Array.isArray(parsed.completed) ? parsed.completed : [],
                quiz: parsed.quiz && typeof parsed.quiz === "object" ? parsed.quiz : {},
            };
        } catch (error) {
            return { completed: [], quiz: {} };
        }
    }

    function saveState() {
        try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
        } catch (error) {
            // The tutorial remains fully usable when storage is disabled.
        }
    }

    function showToast(message) {
        const toast = $("#toast");
        toast.textContent = message;
        toast.classList.add("show");
        window.clearTimeout(toastTimer);
        toastTimer = window.setTimeout(() => toast.classList.remove("show"), 2200);
    }

    function svgElement(name, attributes = {}, text = "") {
        const element = document.createElementNS("http://www.w3.org/2000/svg", name);
        Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, String(value)));
        if (text) {
            element.textContent = text;
        }
        return element;
    }

    function addSvgText(svg, x, y, text, className = "chart-label", anchor = "middle") {
        svg.appendChild(svgElement("text", { x, y, class: className, "text-anchor": anchor }, text));
    }

    function pathFromPoints(points) {
        return points.map((point, index) => `${index === 0 ? "M" : "L"}${point.x.toFixed(2)},${point.y.toFixed(2)}`).join(" ");
    }

    function setupProgress() {
        const sections = $$(".course-section[data-module]");
        const navLinks = $$("#course-nav a");
        const update = () => {
            const marker = window.scrollY + window.innerHeight * 0.4;
            let activeId = null;
            sections.forEach((section) => {
                if (marker >= section.offsetTop) {
                    activeId = section.id || null;
                }
                const completionPoint = section.offsetTop + Math.min(section.offsetHeight * 0.42, 700);
                const module = section.dataset.module;
                if (window.scrollY + window.innerHeight >= completionPoint && !state.completed.includes(module)) {
                    state.completed.push(module);
                    saveState();
                }
            });
            navLinks.forEach((link) => {
                const section = $(link.getAttribute("href"));
                const module = section?.dataset.module;
                link.classList.toggle("active", link.getAttribute("href") === `#${activeId}`);
                link.classList.toggle("complete", Boolean(module && state.completed.includes(module)));
            });
            const courseModules = sections.filter((section) => section.id).map((section) => section.dataset.module);
            const completedCount = courseModules.filter((module) => state.completed.includes(module)).length;
            const percent = Math.round((completedCount / courseModules.length) * 100);
            $("#progress-label").textContent = `学习进度 ${percent}%`;
            $("#progress-bar").style.width = `${percent}%`;
        };
        let scheduled = false;
        window.addEventListener("scroll", () => {
            if (!scheduled) {
                scheduled = true;
                window.requestAnimationFrame(() => {
                    update();
                    scheduled = false;
                });
            }
        }, { passive: true });
        window.addEventListener("resize", update);
        $("#reset-progress").addEventListener("click", () => {
            state.completed = [];
            state.quiz = {};
            saveState();
            renderQuiz();
            update();
            showToast("学习进度已重置");
        });
        update();
    }

    function getRecipeInput() {
        return {
            gpus: $("#recipe-gpus").value,
            envsPerGpu: $("#recipe-envs").value,
            horizon: $("#recipe-horizon").value,
            minibatches: $("#recipe-minibatches").value,
            epochs: $("#recipe-epochs").value,
            totalSteps: $("#recipe-total").value,
            collectMs: $("#recipe-collect-ms").value,
            learnMs: $("#recipe-learn-ms").value,
        };
    }

    function renderRecipe() {
        const recipe = core.calculateRecipe(getRecipeInput());
        $("#out-global-batch").textContent = integerFormatter.format(recipe.globalBatch);
        $("#out-local-batch").textContent = integerFormatter.format(recipe.localBatch);
        $("#out-effective-minibatch").textContent = numberFormatter.format(recipe.effectiveMinibatch);
        $("#out-trajectories").textContent = numberFormatter.format(recipe.trajectoriesPerRankMinibatch);
        $("#out-optimizer-steps").textContent = integerFormatter.format(recipe.optimizerStepsPerUpdate);
        $("#out-updates").textContent = integerFormatter.format(recipe.updates);
        $("#out-fps").textContent = integerFormatter.format(recipe.endToEndFps);
        const warnings = $("#recipe-warnings");
        warnings.replaceChildren(...recipe.warnings.map((warning) => {
            const item = document.createElement("div");
            item.className = `warning-item ${warning.level}`;
            item.textContent = warning.text;
            return item;
        }));
    }

    function setupRecipeLab() {
        $("#recipe-form").addEventListener("input", renderRecipe);
        $$('[data-recipe-preset]').forEach((button) => {
            button.addEventListener("click", () => {
                const preset = core.RECIPE_PRESETS[button.dataset.recipePreset];
                $("#recipe-gpus").value = preset.gpus;
                $("#recipe-envs").value = preset.envsPerGpu;
                $("#recipe-horizon").value = preset.horizon;
                $("#recipe-minibatches").value = preset.minibatches;
                $("#recipe-epochs").value = preset.epochs;
                $("#recipe-total").value = preset.totalSteps;
                $("#recipe-collect-ms").value = preset.collectMs;
                $("#recipe-learn-ms").value = preset.learnMs;
                renderRecipe();
            });
        });
        renderRecipe();
    }

    function renderObjectiveChart() {
        const advantage = Number($("#advantage-range").value);
        const epsilon = Number($("#clip-range").value);
        $("#advantage-output").textContent = `${advantage >= 0 ? "+" : ""}${advantage.toFixed(2)}`;
        $("#clip-output").textContent = epsilon.toFixed(2);
        const svg = $("#objective-chart");
        svg.replaceChildren();
        const width = 720;
        const height = 330;
        const margin = { left: 60, right: 24, top: 25, bottom: 48 };
        const plotWidth = width - margin.left - margin.right;
        const plotHeight = height - margin.top - margin.bottom;
        const xMin = 0.4;
        const xMax = 1.6;
        const maxAbsY = Math.max(0.5, Math.abs(advantage) * 1.75);
        const yMin = -maxAbsY;
        const yMax = maxAbsY;
        const xScale = (value) => margin.left + ((value - xMin) / (xMax - xMin)) * plotWidth;
        const yScale = (value) => margin.top + ((yMax - value) / (yMax - yMin)) * plotHeight;

        for (let index = 0; index <= 4; index += 1) {
            const y = margin.top + (plotHeight * index) / 4;
            svg.appendChild(svgElement("line", { x1: margin.left, y1: y, x2: width - margin.right, y2: y, class: "chart-grid" }));
            const value = yMax - ((yMax - yMin) * index) / 4;
            addSvgText(svg, margin.left - 9, y + 4, value.toFixed(1), "chart-label", "end");
        }
        [0.4, 0.7, 1.0, 1.3, 1.6].forEach((value) => {
            const x = xScale(value);
            svg.appendChild(svgElement("line", { x1: x, y1: margin.top, x2: x, y2: height - margin.bottom, class: "chart-grid" }));
            addSvgText(svg, x, height - 21, value.toFixed(1));
        });
        const clipLeft = xScale(1 - epsilon);
        const clipRight = xScale(1 + epsilon);
        svg.appendChild(svgElement("rect", {
            x: advantage >= 0 ? clipRight : margin.left,
            y: margin.top,
            width: advantage >= 0 ? width - margin.right - clipRight : clipLeft - margin.left,
            height: plotHeight,
            fill: "rgba(255, 189, 89, 0.08)",
        }));
        [1 - epsilon, 1, 1 + epsilon].forEach((value, index) => {
            const x = xScale(value);
            svg.appendChild(svgElement("line", {
                x1: x,
                y1: margin.top,
                x2: x,
                y2: height - margin.bottom,
                stroke: index === 1 ? "#57e6e6" : "#ffbd59",
                "stroke-dasharray": index === 1 ? "3 5" : "6 5",
                opacity: index === 1 ? 0.7 : 0.9,
            }));
        });
        const rawPoints = [];
        const clippedPoints = [];
        for (let index = 0; index <= 160; index += 1) {
            const ratio = xMin + ((xMax - xMin) * index) / 160;
            const objective = core.ppoObjective(ratio, advantage, epsilon);
            rawPoints.push({ x: xScale(ratio), y: yScale(objective.raw) });
            clippedPoints.push({ x: xScale(ratio), y: yScale(objective.objective) });
        }
        svg.appendChild(svgElement("path", {
            d: pathFromPoints(rawPoints), fill: "none", stroke: "#718790", "stroke-width": 2, "stroke-dasharray": "5 5",
        }));
        svg.appendChild(svgElement("path", {
            d: pathFromPoints(clippedPoints), fill: "none", stroke: "#b9f45f", "stroke-width": 4, "stroke-linecap": "round",
        }));
        addSvgText(svg, width / 2, height - 3, "概率比 r = π_new / π_old", "chart-title");
        addSvgText(svg, margin.left + 7, margin.top + 14, "目标值", "chart-title", "start");
        addSvgText(svg, width - margin.right, margin.top + 14, "绿色：实际 clipped objective", "chart-label", "end");
        const direction = advantage >= 0
            ? `Â > 0：这次动作比预期好。提高它的概率有收益，但 r > ${(1 + epsilon).toFixed(2)} 后收益被截平，防止一次推得过猛。`
            : `Â < 0：这次动作比预期差。降低它的概率有收益，但 r < ${(1 - epsilon).toFixed(2)} 后收益被截平，避免一次把概率压得过低。`;
        $("#objective-reading").innerHTML = `<strong>${advantage >= 0 ? "奖励好动作" : "抑制坏动作"}</strong>${direction}`;
    }

    function setupObjectiveLab() {
        $("#advantage-range").addEventListener("input", renderObjectiveChart);
        $("#clip-range").addEventListener("input", renderObjectiveChart);
        renderObjectiveChart();
    }

    const scalingCopy = {
        weak: {
            title: "弱扩展：每张卡保持相同环境数，吞吐最容易接近线性增长。",
            body: "代价是 G 翻倍时 global rollout 也翻倍；固定总步数下策略更新次数减半。它改变了优化问题，必须重调或至少验证样本效率。",
        },
        strong: {
            title: "强扩展：保持全局 rollout 不变，尽量保留样本效率语义。",
            body: "总环境平均分到更多卡，每卡工作量下降，kernel occupancy 和通信/计算比可能变差。它适合模型更新很重或单卡已放不下的情况。",
        },
        hybrid: {
            title: "混合扩展：global rollout 随 G 次线性增长。",
            body: "在策略刷新频率与每卡利用率之间折中。常见做法是让总环境约按 √G 增长，然后以实测曲线修正，而不是把 √G 当定律。",
        },
    };

    function currentScalingMode() {
        return $("[data-scaling-mode][aria-selected='true']").dataset.scalingMode;
    }

    function renderScalingChart() {
        const mode = currentScalingMode();
        const baseEnvs = Number($("#scale-env-range").value);
        const communication = Number($("#scale-comm-range").value);
        const samplePenalty = Number($("#scale-sample-range").value);
        $("#scale-env-output").textContent = String(baseEnvs);
        $("#scale-comm-output").textContent = `${communication}%`;
        $("#scale-sample-output").textContent = samplePenalty.toFixed(2);
        const copy = scalingCopy[mode];
        $("#scaling-explainer").innerHTML = `<strong>${copy.title}</strong><br>${copy.body}`;
        const data = core.scalingSeries({ mode, baseEnvs, communication, samplePenalty });
        const svg = $("#scaling-chart");
        svg.replaceChildren();
        const width = 720;
        const height = 360;
        const margin = { left: 60, right: 28, top: 34, bottom: 55 };
        const plotWidth = width - margin.left - margin.right;
        const plotHeight = height - margin.top - margin.bottom;
        const maxThroughput = Math.max(...data.map((item) => item.throughput)) * 1.12;
        const maxTime = Math.max(...data.map((item) => item.timeToQuality)) * 1.15;
        const xScale = (index) => margin.left + (plotWidth * index) / (data.length - 1);
        const throughputY = (value) => margin.top + plotHeight * (1 - value / maxThroughput);
        const timeY = (value) => margin.top + plotHeight * (value / maxTime);
        for (let index = 0; index <= 4; index += 1) {
            const y = margin.top + (plotHeight * index) / 4;
            svg.appendChild(svgElement("line", { x1: margin.left, y1: y, x2: width - margin.right, y2: y, class: "chart-grid" }));
        }
        data.forEach((item, index) => {
            const x = xScale(index);
            svg.appendChild(svgElement("line", { x1: x, y1: margin.top, x2: x, y2: height - margin.bottom, class: "chart-grid" }));
            addSvgText(svg, x, height - 28, `${item.gpus} GPU`);
            addSvgText(svg, x, height - 12, `E≈${Math.round(item.envsPerGpu)}`, "chart-label");
        });
        const throughputPoints = data.map((item, index) => ({ x: xScale(index), y: throughputY(item.throughput) }));
        const timePoints = data.map((item, index) => ({ x: xScale(index), y: timeY(item.timeToQuality) }));
        svg.appendChild(svgElement("path", { d: pathFromPoints(throughputPoints), fill: "none", stroke: "#57e6e6", "stroke-width": 4 }));
        svg.appendChild(svgElement("path", { d: pathFromPoints(timePoints), fill: "none", stroke: "#ffbd59", "stroke-width": 4 }));
        throughputPoints.forEach((point) => svg.appendChild(svgElement("circle", { cx: point.x, cy: point.y, r: 5, fill: "#57e6e6" })));
        timePoints.forEach((point) => svg.appendChild(svgElement("circle", { cx: point.x, cy: point.y, r: 5, fill: "#ffbd59" })));
        addSvgText(svg, margin.left, 17, "● 归一化吞吐（越高越好）", "chart-title", "start");
        addSvgText(svg, margin.left + 220, 17, "● 达标时间（越低越好）", "chart-title", "start");
        const fastest = data.reduce((best, item) => item.timeToQuality < best.timeToQuality ? item : best, data[0]);
        $("#scaling-reading").innerHTML = `<strong>这个概念模型的最优点：${fastest.gpus} GPU</strong>到该点时，每卡约 ${Math.round(fastest.envsPerGpu)} 个环境；吞吐为单卡的 ${fastest.throughput.toFixed(2)}×，样本需求模型为 ${fastest.samplesToQuality.toFixed(2)}×。请用真实 profiling 和固定 eval 替换模型数值。`;
    }

    function setupScalingLab() {
        $$('[data-scaling-mode]').forEach((button) => {
            button.addEventListener("click", () => {
                $$('[data-scaling-mode]').forEach((candidate) => candidate.setAttribute("aria-selected", String(candidate === button)));
                renderScalingChart();
            });
        });
        ["#scale-env-range", "#scale-comm-range", "#scale-sample-range"].forEach((selector) => {
            $(selector).addEventListener("input", renderScalingChart);
        });
        renderScalingChart();
    }

    const diagnostics = {
        highFpsLowLearning: {
            title: "高吞吐、低学习速度：先怀疑策略刷新，而不是继续加环境。",
            summary: "这是 GPU on-policy 训练最典型的混淆：每秒 transition 更多，但达到门槛所需 transition 也暴涨。",
            steps: [
                "<b>先做正确性审计：</b>固定 evaluator、视频、invalid、timeout bootstrap、reward/observation normalization。若合同错，任何超参解释都无效。",
                "<b>计算 B=G·E·H：</b>与能学习的基线比较 global rollout 和预算内 updates；画 success-vs-steps，而不只看 success-vs-time。",
                "<b>固定任务需要的 H，优先降低 E：</b>做 0.5×/0.75×/1× B screening。同步记录 FPS，选择 time-to-quality Pareto 点。",
                "<b>再调 K/P：</b>保证 recurrent 每卡每 minibatch 有足够完整轨迹，再看 KL 与 clip fraction 决定更新太弱还是太强。",
            ],
        },
        klSpike: {
            title: "KL 爆炸：实际策略步幅已经失控。",
            summary: "clip 不是硬约束。多个 epoch、过高 LR、异常 advantage 或 normalization 漂移都能让最终策略跨得很远。",
            steps: [
                "<b>定位发生在哪个 minibatch/epoch：</b>若第一步就爆，检查 LR、advantage 和输入数值；若后期爆，数据复用过强的可能性更高。",
                "<b>降低 LR 上限或启用可靠的 adaptive KL：</b>先限制最大步幅，再考虑减少 P。不要同时改五项。",
                "<b>检查 clip fraction、gradient norm、action std：</b>确认是普遍大更新还是少数异常 batch。",
                "<b>从最后健康 checkpoint 复现：</b>数值失控后的轨迹分布已经改变，继续跑通常不是有效验证。",
            ],
        },
        noUpdate: {
            title: "指标平稳但不学：稳定也可能只是梯度无效。",
            summary: "极小 KL 与近零 clip fraction 表明新策略几乎没有离开旧策略，但根因可能在优化器之前。",
            steps: [
                "<b>检查 reward、return、advantage 分布：</b>advantage 是否全零、极端偏斜或在跨 rank 归一化时被错误抹平？",
                "<b>检查 critic：</b>value loss、explained variance 与 timeout target；错误 value 会让 GAE 信号失真。",
                "<b>若信号健康，再增大步幅：</b>小幅提高 LR 或减少过大的有效 minibatch，并观察 KL 是否进入可控区间。",
                "<b>检查网络状态：</b>RNN hidden state、mask、actor/critic obs 是否按合同接入，参数是否真的进入 optimizer。",
            ],
        },
        scalingPlateau: {
            title: "加卡不加速：先分解时间，而不是猜 NCCL。",
            summary: "端到端迭代由最慢 rank 决定；单个 CPU feeder、环境初始化、同步点和频繁 all-reduce 都可能成为瓶颈。",
            steps: [
                "<b>分别计时 collect / learn / communication / logging / eval：</b>先确认增长停在哪一段。",
                "<b>查看每 rank 分布：</b>一个 straggler 会让所有卡在 collective 等待；检查环境数、episode、GPU 型号和频率是否一致。",
                "<b>检查每卡工作量：</b>强扩展下 E 太小会让 kernel 不饱和；弱扩展下 K 很大则会增加 all-reduce 次数。",
                "<b>隔离非训练 I/O：</b>只让 rank 0 写日志/视频；评估安排到明确里程碑，报告摊销后的时间。",
            ],
        },
        seedVariance: {
            title: "种子方差大：不要用单次峰值继续精调。",
            summary: "它可能来自探索不足、稀疏成功、critic 不稳、reset 分布分层，或评估 episode 太少。",
            steps: [
                "<b>先量化统计噪声：</b>固定更多 evaluator episodes；区分训练 seed 方差与评估抽样方差。",
                "<b>叠加中间学习曲线：</b>终点相同但学习时间不同，说明 recipe 靠偶然探索进入成功盆地。",
                "<b>检查 entropy/action std 与成功样本占比：</b>探索过早坍缩时，单 seed 可能偶然成功。",
                "<b>用至少 3 个 seed 选择配方：</b>报告均值、标准差、最差 seed 和 invalid，而非只报最好 checkpoint。",
            ],
        },
        invalidPhysics: {
            title: "穿模或 invalid：立即停止把成功率当训练证据。",
            summary: "这不是可用 reward 惩罚修饰的小问题；策略正在利用仿真漏洞，观测到的“收敛”没有任务意义。",
            steps: [
                "<b>暂停长期训练并保留失败视频/checkpoint：</b>它们是复现证据，不进入模型选择。",
                "<b>核对渲染状态与 GPU 碰撞状态：</b>尤其检查静态 body 随机化、mocap/data/model 写入语义、world 隔离和 reset。",
                "<b>做接触级回归：</b>penetration、force、pose、safety gate、invalid 逐 episode 记录；CPU/GPU 合同用确定性动作对照。",
                "<b>修复后从头训练：</b>漏洞策略的数据分布与 optimizer state 已污染，不应恢复为正式 run。",
            ],
        },
    };

    function renderDiagnostic(key) {
        const item = diagnostics[key];
        $("#diagnostic-result").innerHTML = `<span class="lab-tag">检查顺序</span><h3>${item.title}</h3><p>${item.summary}</p><ol>${item.steps.map((step) => `<li>${step}</li>`).join("")}</ol>`;
    }

    function setupDiagnostics() {
        $$('[data-diagnostic]').forEach((button) => {
            button.addEventListener("click", () => {
                $$('[data-diagnostic]').forEach((candidate) => candidate.setAttribute("aria-selected", String(candidate === button)));
                renderDiagnostic(button.dataset.diagnostic);
            });
        });
        renderDiagnostic("highFpsLowLearning");
    }

    function getMachineInput() {
        return {
            gpus: $("#machine-gpus").value,
            memoryGb: $("#machine-memory").value,
            capacity: $("#machine-capacity").value,
            baselineBatch: $("#machine-baseline-batch").value,
            horizon: $("#machine-horizon").value,
            targetMinibatch: $("#machine-minibatch").value,
            recurrent: $("#machine-recurrent").value,
            interconnect: $("#machine-interconnect").value,
        };
    }

    function renderMachinePlan() {
        latestMachinePlan = core.recommendMachinePlan(getMachineInput());
        const candidates = latestMachinePlan.candidates.map((candidate) => (
            `<div class="candidate"><b>E${candidate.envsPerGpu}</b><span>K=${candidate.minibatches} · B=${integerFormatter.format(candidate.globalBatch)} · M≈${integerFormatter.format(candidate.effectiveMinibatch)}</span><small>${candidate.trajectoriesPerRankMinibatch.toFixed(1)} 轨迹/卡/MB · ${candidate.batchRatio.toFixed(2)}× 参考 B</small></div>`
        )).join("");
        $("#machine-plan").innerHTML = `<span class="lab-tag">第一轮，而非最终答案</span><h3>固定 H=${latestMachinePlan.horizon}，参考配方从 K=${latestMachinePlan.minibatches} 起步</h3><p>候选围绕已知样本高效 global batch；K 随 B 配平有效 minibatch，并受单卡安全容量约束。</p><div class="candidate-grid">${candidates}</div><ul>${latestMachinePlan.notes.map((note) => `<li>${note}</li>`).join("")}</ul>`;
    }

    function setupMachineWizard() {
        $("#machine-form").addEventListener("input", renderMachinePlan);
        $("#copy-plan").addEventListener("click", async () => {
            if (!latestMachinePlan) {
                return;
            }
            try {
                await navigator.clipboard.writeText(core.formatPlan(latestMachinePlan));
                showToast("实验计划已复制");
            } catch (error) {
                showToast("浏览器禁止剪贴板，请通过本地 HTTP 打开后重试");
            }
        });
        renderMachinePlan();
    }

    const caseMetricConfig = {
        success: { label: "严格成功率", suffix: "%", max: 100, color: "#57e6e6" },
        batch: { label: "global rollout", suffix: "", max: 140000, color: "#72a9ff" },
        time: { label: "纯训练时间", suffix: "s", max: 360, color: "#ffbd59" },
    };

    function renderCaseChart(metric = "success") {
        const config = caseMetricConfig[metric];
        const data = core.FORCEBENCH_DATA;
        const svg = $("#case-chart");
        svg.replaceChildren();
        const width = 900;
        const height = 430;
        const margin = { left: 75, right: 30, top: 42, bottom: 76 };
        const plotWidth = width - margin.left - margin.right;
        const plotHeight = height - margin.top - margin.bottom;
        const yScale = (value) => margin.top + plotHeight * (1 - value / config.max);
        for (let index = 0; index <= 5; index += 1) {
            const value = (config.max * index) / 5;
            const y = yScale(value);
            svg.appendChild(svgElement("line", { x1: margin.left, y1: y, x2: width - margin.right, y2: y, class: "chart-grid" }));
            const label = metric === "batch" ? `${Math.round(value / 1000)}k` : `${Math.round(value)}${config.suffix}`;
            addSvgText(svg, margin.left - 12, y + 4, label, "chart-label", "end");
        }
        if (metric === "success") {
            const targetY = yScale(83.5);
            svg.appendChild(svgElement("line", { x1: margin.left, y1: targetY, x2: width - margin.right, y2: targetY, stroke: "#ffbd59", "stroke-width": 2, "stroke-dasharray": "7 6" }));
            addSvgText(svg, width - margin.right, targetY - 7, "旧目标 83.5%", "chart-title", "end");
        }
        const slotWidth = plotWidth / data.length;
        const barWidth = Math.min(92, slotWidth * 0.58);
        data.forEach((item, index) => {
            const rawValue = metric === "success" ? item.success : metric === "batch" ? item.globalBatch : item.timeSeconds;
            const centerX = margin.left + slotWidth * (index + 0.5);
            if (rawValue === null) {
                const y = height - margin.bottom - 24;
                addSvgText(svg, centerX, y, "未记录", "chart-label");
                svg.appendChild(svgElement("line", { x1: centerX - 25, y1: y + 8, x2: centerX + 25, y2: y + 8, stroke: "#718790", "stroke-dasharray": "4 4" }));
            } else {
                const y = yScale(rawValue);
                const barHeight = height - margin.bottom - y;
                svg.appendChild(svgElement("rect", { x: centerX - barWidth / 2, y, width: barWidth, height: barHeight, rx: 7, fill: config.color, opacity: item.envs === 64 ? 1 : 0.62 }));
                const label = metric === "batch" ? `${Math.round(rawValue / 1024)}k` : `${rawValue}${config.suffix}`;
                addSvgText(svg, centerX, Math.max(25, y - 10), label, "chart-title");
            }
            addSvgText(svg, centerX, height - 48, `E${item.envs} / K${item.minibatches}`, "chart-title");
            addSvgText(svg, centerX, height - 29, `B=${Math.round(item.globalBatch / 1024)}k`, "chart-label");
        });
        addSvgText(svg, margin.left, 18, config.label, "chart-title", "start");
        const readings = {
            success: "E256 把 K 从 4 改到 16 后仍只有 30.86%，说明主矛盾不是单独的 minibatch 切分，而是 131,072 的 global rollout 让策略刷新过慢。E64 达到 92.58%。",
            batch: "E64 把 global rollout 从 E256 的 131,072 降到 32,768：固定 1.179648M 步内，策略更新机会从 9 次增加到 36 次左右。更新更频繁并不保证必然更好，E96 的失败证明仍需实测。",
            time: "可核对的记录只有 E96（约 214 秒）和 E64 seed 0（约 321 秒）。E96 墙钟更短却只成功 3.13%；E64 多花约 107 秒，但真正跨过质量门槛。未记录项明确显示为 N/A，不补造数据。",
        };
        $("#case-reading").innerHTML = `<strong>${config.label}告诉我们的机制</strong>${readings[metric]}`;
        $$('[data-case-metric]').forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.caseMetric === metric)));
    }

    function setupCaseChart() {
        $$('[data-case-metric]').forEach((button) => button.addEventListener("click", () => renderCaseChart(button.dataset.caseMetric)));
        renderCaseChart("success");
    }

    const quizQuestions = [
        {
            question: "4 张卡、每卡 64 环境、H=128。一次策略更新前会采多少 transition？",
            options: ["8,192", "32,768", "131,072"],
            correct: 1,
            explanation: "B=G×E×H=4×64×128=32,768。8,192 是每个 rank 的 local batch。",
        },
        {
            question: "加卡时保持每卡环境数不变，最容易被忽略的算法变化是什么？",
            options: ["actor 参数量变大", "global rollout 增大，策略刷新变少", "γ 自动变小"],
            correct: 1,
            explanation: "MJLab 数据并行中每张卡独立采 E×H，global rollout 随 world size 增大；模型与 γ 不会自动变化。",
        },
        {
            question: "训练 FPS 很高但 success-vs-steps 明显变差，第一轮最有信息量的实验是？",
            options: ["继续增大 E", "固定任务 H，降低 E 做同预算对照", "只把 entropy 乘 10"],
            correct: 1,
            explanation: "这直接检验 global rollout/策略刷新假设，同时保留任务时间上下文。entropy 是后层旋钮。",
        },
        {
            question: "视频显示 peg 穿模，但 evaluator success 很高。正确决策是？",
            options: ["把 reward 再加大", "继续跑完后再说", "停止将该 run 作为证据，修物理合同并重训"],
            correct: 2,
            explanation: "策略利用的是仿真漏洞；训练数据和 optimizer state 已污染，成功率没有任务意义。",
        },
        {
            question: "为什么不能用“optimizer step 数相同”证明 CPU 与 GPU recipe 等价？",
            options: ["GPU 不执行 Adam", "每步的 batch 统计、数据新鲜度和复用方式可能完全不同", "CPU 没有 reward"],
            correct: 1,
            explanation: "M、B、P 不同会改变一次梯度估计、两次采样间的更新次数和旧数据偏移；相同 step 计数没有同等统计含义。",
        },
    ];

    function answerQuiz(questionIndex, optionIndex) {
        state.quiz[String(questionIndex)] = optionIndex;
        saveState();
        renderQuiz();
    }

    function renderQuiz() {
        const container = $("#quiz");
        container.replaceChildren(...quizQuestions.map((question, questionIndex) => {
            const card = document.createElement("article");
            card.className = "quiz-card";
            const title = document.createElement("h3");
            title.textContent = `${questionIndex + 1}. ${question.question}`;
            card.appendChild(title);
            const options = document.createElement("div");
            options.className = "quiz-options";
            const answered = Object.prototype.hasOwnProperty.call(state.quiz, String(questionIndex));
            question.options.forEach((option, optionIndex) => {
                const button = document.createElement("button");
                button.type = "button";
                button.textContent = option;
                if (answered && optionIndex === question.correct) {
                    button.classList.add("correct");
                } else if (answered && optionIndex === state.quiz[String(questionIndex)] && optionIndex !== question.correct) {
                    button.classList.add("wrong");
                }
                button.disabled = answered;
                button.addEventListener("click", () => answerQuiz(questionIndex, optionIndex));
                options.appendChild(button);
            });
            card.appendChild(options);
            if (answered) {
                const explanation = document.createElement("p");
                explanation.className = "quiz-explanation";
                explanation.textContent = question.explanation;
                card.appendChild(explanation);
            }
            return card;
        }));
        const answeredCount = Object.keys(state.quiz).length;
        const correctCount = Object.entries(state.quiz).filter(([index, answer]) => quizQuestions[Number(index)]?.correct === answer).length;
        $("#quiz-summary").textContent = answeredCount === quizQuestions.length
            ? `完成 ${answeredCount} / ${quizQuestions.length} 题 · 正确 ${correctCount} 题${correctCount === quizQuestions.length ? " · 你已经掌握核心框架" : " · 建议回看错题对应模块"}`
            : `完成 ${answeredCount} / ${quizQuestions.length} 题`;
    }

    setupProgress();
    setupRecipeLab();
    setupObjectiveLab();
    setupScalingLab();
    setupDiagnostics();
    setupMachineWizard();
    setupCaseChart();
    renderQuiz();
}());
