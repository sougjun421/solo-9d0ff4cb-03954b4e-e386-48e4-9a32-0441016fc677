/* 拼接组批试验台前端：收集输入 -> POST /api/run -> 渲染对照结果。
 *
 * 关键交互：
 * - “暂存上限 / QK 实算总上限”随请求提交；实算超限时后端返回 400，
 *   前端提示超限并**保留上一次成功结果**（不清空结果区）。
 * - 首次成功运行后才显示结果区；失败但已有旧结果时只在顶部叠加错误提示。
 */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const els = {
    text: $("seqText"),
    cap: $("capInput"),
    vocab: $("vocabInput"),
    lr: $("lrInput"),
    seed: $("seedInput"),
    scratch: $("scratchInput"),
    qkBudget: $("qkBudgetInput"),
    runBtn: $("runBtn"),
    sampleBtn: $("sampleBtn"),
    longBtn: $("longBtn"),
    overcapBtn: $("overcapBtn"),
    clearBtn: $("clearBtn"),
    alertBox: $("alertBox"),
    loadingHint: $("loadingHint"),
    results: $("results"),
    verdict: $("verdictBanner"),
    statDocs: $("statDocs"),
    statPred: $("statPred"),
    statRows: $("statRows"),
    statTail: $("statTail"),
    statCompute: $("statCompute"),
    statComputeBadge: $("statComputeBadge"),
    statScratch: $("statScratch"),
    statScratchBadge: $("statScratchBadge"),
    statDiff: $("statDiff"),
    statDiffBadge: $("statDiffBadge"),
    planWrap: $("planWrap"),
    scoreBars: $("scoreBars"),
    scoreTbody: $("scoreTbody"),
    headSummary: $("headSummary"),
    headThead: $("headThead"),
    headTbody: $("headTbody"),
    equivTbody: $("equivTbody"),
    lossTbody: $("lossTbody"),
    archBox: $("archBox"),
    boundaryBox: $("boundaryBox"),
  };

  const SEG_COLORS = 12;
  // 最近一次成功结果；超限失败时仍保留在结果区，供用户对照。
  let lastGoodData = null;

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtInt(n) {
    return Number(n).toLocaleString("zh-CN");
  }

  function fmtSci(x, digits = 3) {
    if (x === 0 || Number.isNaN(x)) return "0";
    const ax = Math.abs(x);
    if (ax >= 1e-4 && ax < 1e5) return String(Number(x.toPrecision(6)));
    return x.toExponential(digits);
  }

  function fmtPct(x) {
    return `${Number(x).toFixed(2)}%`;
  }

  function showAlert(message, kind, extra) {
    els.alertBox.hidden = false;
    els.alertBox.className = `alert alert-${kind || "error"}`;
    els.alertBox.innerHTML = escapeHtml(message) +
      (extra ? `<div class="alert-extra">${extra}</div>` : "");
  }

  function clearAlert() {
    els.alertBox.hidden = true;
    els.alertBox.innerHTML = "";
  }

  function setLoading(loading) {
    els.runBtn.disabled = loading;
    els.runBtn.textContent = loading ? "正在 NumPy 实跑…" : "▶ 运行对照实验";
    els.loadingHint.hidden = !loading;
  }

  function collectPayload() {
    return {
      text: els.text.value,
      cap: Number(els.cap.value),
      vocab_size: Number(els.vocab.value),
      lr: Number(els.lr.value),
      seed: Number(els.seed.value),
      scratch_budget: Number(els.scratch.value),
      qk_budget: Number(els.qkBudget.value),
    };
  }

  async function fetchExample() {
    const resp = await fetch("/api/example", { headers: { Accept: "application/json" } });
    if (!resp.ok) throw new Error("无法加载示例");
    return resp.json();
  }

  function applySample(sample) {
    els.text.value = sample.text;
    els.cap.value = sample.cap;
    els.vocab.value = sample.vocab_size;
    els.lr.value = sample.lr;
    els.seed.value = sample.seed;
    if (sample.scratch_budget != null) els.scratch.value = sample.scratch_budget;
    if (sample.qk_budget != null) els.qkBudget.value = sample.qk_budget;
    clearAlert();
  }

  function fillSample(kind) {
    return fetchExample()
      .then((data) => {
        if (kind === "overcap") applySample(data.overcap_sample);
        else if (kind === "long") applySample(data.long_sample);
        else applySample(data.sample);
      })
      .catch((err) => showAlert(`加载示例失败：${err.message}`, "error"));
  }

  // ------------------------------------------------------------------ render
  function renderVerdict(data) {
    const cmp = data.comparison;
    const diff = cmp.headline_max_abs_diff;
    const tol = data.tolerance;
    if (cmp.within_tolerance) {
      els.verdict.className = "verdict verdict-pass";
      els.verdict.innerHTML =
        `<span>✅ 单步更新一致：拼接组批与逐篇参照的更新后参数最大绝对差 ` +
        `<code>${fmtSci(diff)}</code> &lt; 容差 <code>${tol}</code></span>` +
        `<span class="verdict-detail">两条路径从同一初始权重出发、损失口径相同、整组各只更新一次；差异仅来自分块矩阵的浮点舍入。</span>`;
    } else {
      els.verdict.className = "verdict verdict-fail";
      els.verdict.innerHTML =
        `<span>❌ 更新不一致：最大绝对差 <code>${fmtSci(diff)}</code> ≥ 容差 <code>${tol}</code>，请检查掩码与损失归一化。</span>`;
    }
  }

  function renderStats(data) {
    const cmp = data.comparison;
    const mc = data.methods.packed.score_counts;
    const scratch = data.methods.packed.scratch;
    els.statDocs.textContent = fmtInt(data.documents.length);
    els.statPred.textContent = fmtInt(data.methods.per_doc.n_predict);
    els.statRows.textContent = fmtInt(data.packing.num_rows);
    els.statTail.textContent =
      `· 尾批 ${data.packing.tail_row_length}/${data.packing.cap} 词元`;

    els.statCompute.textContent = `${fmtInt(data.compute.total_computed_entries)} / ${fmtInt(data.compute.qk_budget_entries)}`;
    const usedPct = (data.compute.total_computed_entries / data.compute.qk_budget_entries) * 100;
    els.statComputeBadge.innerHTML =
      `<span class="pill ${usedPct < 60 ? "pill-pass" : "pill-warn"}">用掉上限 ${fmtPct(usedPct)} · 首遍 ${fmtInt(mc.first_pass_entries)} + 重算 ${fmtInt(mc.recompute_entries)}</span>`;

    els.statScratch.textContent = `${fmtInt(scratch.peak_elements)} 元素`;
    els.statScratchBadge.innerHTML =
      `<span class="pill pill-neutral">分块 ${scratch.block_rows}×${scratch.block_cols} · 上限 ${fmtInt(scratch.budget_elements)}</span>`;

    els.statDiff.textContent = fmtSci(cmp.headline_max_abs_diff);
    els.statDiffBadge.innerHTML = cmp.within_tolerance
      ? `<span class="pill pill-pass">通过浮点误差核对</span>`
      : `<span class="pill pill-fail">超出容差</span>`;
  }

  function renderPlan(data) {
    const cap = data.packing.cap;
    const blocksByRow = data.boundary_checks.per_row || [];
    const rowsHtml = data.packing.rows
      .map((row) => {
        const chips = row.segments
          .map((seg, idx) => {
            const doc = data.documents[seg.doc_index];
            const tokensTitle = escapeHtml(doc.tokens.join(" "));
            const colorClass = `seg-${seg.doc_index % SEG_COLORS}`;
            const boundary =
              idx > 0
                ? `<div class="boundary-mark" title="跨篇边界：位置编码与因果注意力在此重置，禁止跨篇">边界‖重置</div>`
                : "";
            return (
              boundary +
              `<div class="seg-chip ${colorClass}" title="篇 ${seg.doc_index + 1}：${tokensTitle}">` +
              `<span>篇 ${seg.doc_index + 1}</span><span class="seg-len">${seg.length} 词</span>` +
              `</div>`
            );
          })
          .join("");
        const utilPct = Math.round(row.utilization * 100);
        const tailTag = row.is_tail
          ? `<span class="pill pill-warn tail-tag">尾批较短</span>`
          : "";
        const blk = blocksByRow.find((b) => b.row_index === row.row_index);
        const blockTag = blk
          ? `<span class="pill pill-neutral">分块 ${blk.block_rows}×${blk.block_cols}</span>`
          : "";
        return (
          `<div class="plan-row">
             <div class="plan-row-head">
               <span class="plan-row-title">微批 ${row.row_index + 1}（输入行 ${row.row_index + 1}）</span>
               ${tailTag}
               ${blockTag}
               <span class="plan-row-meta">行长度 ${row.length} / 上限 ${cap} · 利用率 ${utilPct}%</span>
               <div class="util-bar"><div class="util-fill" style="width:${utilPct}%"></div></div>
             </div>
             <div class="segment-track">${chips}</div>
           </div>`
        );
      })
      .join("");
    els.planWrap.innerHTML =
      `<p class="hint" style="margin-top:0">贪心 next-fit 组批（按输入顺序）：共 ${data.packing.num_docs} 篇 → ` +
      `${data.packing.num_rows} 个拼接行；色块为不同文档，斜纹分隔带是跨篇边界。` +
      `每行内各篇位置均从 0 起算，块因果掩码保证注意力与下一词元预测不跨篇。</p>` +
      rowsHtml;
  }

  function renderScores(data) {
    const order = ["padded", "packed", "per_doc"];
    const meta = {
      padded: { name: "补齐组批（基线）", desc: "每篇独立成行，右侧补齐到 cap", cls: "padded" },
      packed: { name: "拼接组批（本试验）", desc: "多篇拼入同一行 + 块因果掩码", cls: "packed" },
      per_doc: { name: "逐篇计算（参照）", desc: "每篇单独 L×L 因果注意力", cls: "per_doc" },
    };
    const counts = data.comparison.score_counts;
    const maxRaw = Math.max(...order.map((m) => counts[m].computed_qk_entries));
    const paddedFirst = counts.padded.first_pass_entries;

    // 柱状图（按含重算的实算总量）
    els.scoreBars.innerHTML = order
      .map((m) => {
        const raw = counts[m].computed_qk_entries;
        const width = maxRaw > 0 ? Math.max((raw / maxRaw) * 100, raw > 0 ? 1.2 : 0) : 0;
        return (
          `<div class="bar-row">
             <div class="bar-label">${meta[m].name}</div>
             <div class="bar-track"><div class="bar-fill ${meta[m].cls}" style="width:${width}%"></div></div>
             <div class="bar-value">${fmtInt(raw)} 元素</div>
           </div>`
        );
      })
      .join("");

    // 表格
    els.scoreTbody.innerHTML = order
      .map((m) => {
        const c = counts[m];
        const method = data.methods[m];
        const scratch = method.scratch;
        const struct =
          m === "padded"
            ? `${data.documents.length} 行 × ${data.config.cap}²`
            : m === "packed"
              ? data.packing.rows.map((r) => `${r.length}²`).join(" + ")
              : data.documents.map((d) => `${d.length}²`).join(" + ");
        let rel;
        if (m === "padded") {
          rel = `<span class="muted-cell">基准 100%</span>`;
        } else {
          const pct = paddedFirst > 0 ? ((c.first_pass_entries - paddedFirst) / paddedFirst) * 100 : 0;
          const cls = pct < 0 ? "good" : "bad";
          rel = `<span class="${cls}">${pct < 0 ? "少算 " : "多算 "}${fmtPct(Math.abs(pct))} 首遍</span>`;
        }
        return (
          `<tr>
             <td><div class="method-name">${meta[m].name}</div><div class="method-desc">${meta[m].desc}</div></td>
             <td class="num">${escapeHtml(struct)}</td>
             <td class="num">${scratch.block_rows}×${scratch.block_cols}</td>
             <td class="num"><b>${fmtInt(c.computed_qk_entries)}</b><div class="method-desc">${fmtInt(c.first_pass_entries)} + ${fmtInt(c.recompute_entries)}</div></td>
             <td class="num">${fmtInt(c.surviving_pairs)}</td>
             <td class="num muted-cell">${fmtInt(c.masked_entries)}</td>
             <td class="num">${rel}</td>
           </tr>`
        );
      })
      .join("");
  }

  function renderUpdatedHead(data) {
    const s = data.methods.packed.updated_head;
    const dModel = data.architecture.d_model;
    const vocab = data.architecture.vocab_size;
    els.headSummary.innerHTML =
      `<div class="arch-item"><span class="k">W_out 形状</span>${dModel} × ${vocab}（d_model × vocab）</div>
       <div class="arch-item"><span class="k">b_out 形状</span>${vocab}（vocab）</div>
       <div class="arch-item"><span class="k">更新方式</span>整组一次 SGD，lr=${data.config.lr}，seed=${data.config.seed}</div>
       <div class="arch-item"><span class="k">本次产物</span>取“拼接组批”列，其余两列仅作一致性对照</div>`;

    // W_out 数值表：每行一个 d_model 维度、每列一个词元 id，均取“拼接组批”产物；
    // b_out 附在最后一行为独立行。三套参数的差异在下方摘要里给出。
    const wPacked = s.w_out;
    const bPacked = s.b_out;
    els.headThead.innerHTML =
      `<th>维度 / 词元 id</th>` +
      Array.from({ length: vocab }, (_, j) => `<th class="num">${j}</th>`).join("");
    const wRows = wPacked
      .map((row, i) => {
        const cells = row.map((v) => `<td class="num mono-cell">${Number(v).toFixed(4)}</td>`).join("");
        return `<tr><th class="row-head">d${i}</th>${cells}</tr>`;
      })
      .join("");
    const bRow =
      `<tr><th class="row-head">b_out</th>` +
      bPacked.map((v) => `<td class="num mono-cell">${Number(v).toFixed(4)}</td>`).join("") +
      `</tr>`;
    els.headTbody.innerHTML = wRows + bRow;

    // 三列差异摘要
    const cmp = data.comparison;
    const diffSummary =
      `<div class="arch-item"><span class="k">拼接 vs 逐篇</span>max|ΔW_out| = ${fmtSci(cmp.packed_vs_per_doc.max_abs_diff_w)}，max|Δb_out| = ${fmtSci(cmp.packed_vs_per_doc.max_abs_diff_b)}</div>
       <div class="arch-item"><span class="k">补齐 vs 逐篇</span>max|ΔW_out| = ${fmtSci(cmp.padded_vs_per_doc.max_abs_diff_w)}，max|Δb_out| = ${fmtSci(cmp.padded_vs_per_doc.max_abs_diff_b)}</div>`;
    els.headSummary.innerHTML += diffSummary;
  }

  function renderEquivalence(data) {
    const pk = data.comparison.packed_vs_per_doc;
    const pad = data.comparison.padded_vs_per_doc;
    const rows = [
      ["更新后参数最大绝对差", "max_abs_diff_params", "W_out 与 b_out 合并取 max；任务要求的核心指标"],
      ["权重 W_out 最大绝对差", "max_abs_diff_w", "(d × V) 词元预测层权重"],
      ["偏置 b_out 最大绝对差", "max_abs_diff_b", "(V,)"],
      ["权重梯度最大绝对差", "max_abs_grad_w", "单步更新前的解析梯度"],
      ["偏置梯度最大绝对差", "max_abs_grad_b", ""],
      ["预测位置隐藏态最大绝对差", "max_abs_hidden", "注意力输出在参与预测位置上的差异"],
      ["初始 logits 最大绝对差", "max_abs_logits", "同一初始预测层下的 logits 差异"],
      ["损失绝对差", "loss_abs_diff", "全局平均交叉熵"],
    ];
    els.equivTbody.innerHTML = rows
      .map(([label, key, note]) => {
        const v1 = pk[key];
        const v2 = pad[key];
        const pass1 = key === "max_abs_diff_params" ? data.comparison.within_tolerance : true;
        return (
          `<tr>
             <td>${escapeHtml(label)}</td>
             <td class="num ${pass1 ? "good" : "bad"}">${fmtSci(v1)}</td>
             <td class="num">${fmtSci(v2)}</td>
             <td class="muted-cell" style="font-size:12.5px">${escapeHtml(note)}</td>
           </tr>`
        );
      })
      .join("");

    const methods = ["packed", "padded", "per_doc"];
    els.lossTbody.innerHTML = methods
      .map((m) => {
        const r = data.methods[m];
        return (
          `<tr>
             <td><span class="method-name">${escapeHtml(r.label)}</span></td>
             <td class="num"><b>${r.loss.toFixed(6)}</b></td>
             <td class="num">${fmtInt(r.n_predict)}</td>
             <td class="num">${fmtSci(r.grad_norm_w, 4)}</td>
           </tr>`
        );
      })
      .join("");

    const a = data.architecture;
    els.archBox.innerHTML =
      `<div class="arch-grid">
         <div class="arch-item"><span class="k">模型</span>${escapeHtml(a.model)}；d=${a.d_model}，V=${a.vocab_size}，缩放 1/√d</div>
         <div class="arch-item"><span class="k">唯一训练参数</span>${escapeHtml(a.trained_parameters.join("，"))}</div>
         <div class="arch-item"><span class="k">冻结参数 / 初始权重</span>${escapeHtml(a.frozen_parameters.join("；"))}</div>
         <div class="arch-item"><span class="k">优化器与更新次数</span>${escapeHtml(a.optimizer)}</div>
         <div class="arch-item"><span class="k">损失</span>${escapeHtml(a.loss)}</div>
         <div class="arch-item"><span class="k">注意力调度</span>${escapeHtml(a.attention_schedule)}</div>
         <div class="arch-item"><span class="k">尾批处理</span>尾批行更短时只统计其真实预测词元，全局分母为全部有效预测位置数，不补零损失</div>
       </div>`;
  }

  function renderBoundary(data) {
    const b = data.boundary_checks;
    const ok = b.all_cross_attention_exactly_zero && b.target_order_matches_within_doc_next_tokens;
    const perRow = b.per_row
      .map(
        (r) => `
        <div class="boundary-card">
          <h3>拼接微批 ${r.row_index + 1}（行长度 ${r.length}）</h3>
          <div class="boundary-line">分块形状：${r.block_rows}×${r.block_cols}（暂存峰值 ${fmtInt(r.scratch_peak_elements)} 元素）</div>
          <div class="boundary-line">跨篇 QK 元素数：${fmtInt(r.cross_segment_entries)}</div>
          <div class="boundary-line">跨篇注意力权重最大值：${fmtSci(r.max_cross_segment_attention)}</div>
          <div class="boundary-line">跨篇注意力权重求和：${fmtSci(r.cross_segment_attention_sum)}</div>
          <div class="check-row">
            <span class="check-icon ${r.max_cross_segment_attention === 0 ? "check-ok" : "check-no"}">${r.max_cross_segment_attention === 0 ? "✓" : "✕"}</span>
            <span>${r.max_cross_segment_attention === 0 ? "跨篇注意力被块掩码完全置零" : "发现跨篇注意力泄漏！"}</span>
          </div>
        </div>`
      )
      .join("");
    els.boundaryBox.innerHTML =
      `<div class="check-row">
         <span class="check-icon ${b.all_cross_attention_exactly_zero ? "check-ok" : "check-no"}">${b.all_cross_attention_exactly_zero ? "✓" : "✕"}</span>
         <span><b>所有拼接行的跨篇注意力权重最大值 = ${fmtSci(b.packed_max_cross_segment_attention)}</b>（softmax 后严格为 0）</span>
       </div>
       <div class="check-row">
         <span class="check-icon ${b.target_order_matches_within_doc_next_tokens ? "check-ok" : "check-no"}">${b.target_order_matches_within_doc_next_tokens ? "✓" : "✕"}</span>
         <span>预测目标序列与“各篇内部 tokens[1:] 拼接”逐元素相等——最后一篇/每篇末位不会把下一篇首词当作预测目标。</span>
       </div>
       <div class="boundary-grid" style="margin-top:12px">${perRow}</div>`;
  }

  function renderResult(data) {
    clearAlert();
    els.results.hidden = false;
    renderVerdict(data);
    renderStats(data);
    renderPlan(data);
    renderScores(data);
    renderUpdatedHead(data);
    renderEquivalence(data);
    renderBoundary(data);
  }

  function renderLimitError(data) {
    if (data.error_type === "compute_limit") {
      const detail =
        `<div>本次训练已停止，未产生新的参数更新。已用 ${fmtInt(data.used_entries)} / 上限 ${fmtInt(data.qk_budget)}；` +
        `下一块还需 ${fmtInt(data.next_entries)}，累计会到 ${fmtInt(data.would_be_total)}。` +
        `已完成的方法：${(data.completed_methods || []).length ? escapeHtml(data.completed_methods.join(" → ")) : "无"}。</div>` +
        (lastGoodData
          ? `<div>下方仍显示上一次成功结果（QK 实算 ${fmtInt(lastGoodData.compute.total_computed_entries)} 元素）。</div>`
          : "");
      showAlert(`⛔ ${data.error}`, "limit", detail);
      return;
    }
    if (data.error_type === "scratch_limit") {
      showAlert(`⛔ ${data.error}`, "limit",
        lastGoodData ? "<div>下方仍显示上一次成功结果。</div>" : "");
      return;
    }
    // 其他输入错误（组批超限、词表越界等）：不保留旧结果的误导性。
    showAlert(data.error || "请求失败", "error",
      lastGoodData ? "<div>（下方是上一次成功结果，本次输入未生效。）</div>" : "");
  }

  async function runExperiment() {
    clearAlert();
    setLoading(true);
    try {
      const resp = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(collectPayload()),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        renderLimitError(data);
        return;
      }
      lastGoodData = data;
      renderResult(data);
      els.results.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      showAlert(`请求后端失败：${err.message}。请确认 Flask 服务已启动。`, "error");
    } finally {
      setLoading(false);
    }
  }

  // ------------------------------------------------------------------ events
  els.runBtn.addEventListener("click", runExperiment);
  els.sampleBtn.addEventListener("click", () => fillSample("sample"));
  els.longBtn.addEventListener("click", () => fillSample("long").then(() => runExperiment()));
  els.overcapBtn.addEventListener("click", () => {
    // 超限示例填入后直接运行，让用户立刻看到“调大上限”提示。
    fillSample("overcap").then(() => runExperiment());
  });
  els.clearBtn.addEventListener("click", () => {
    els.text.value = "";
    clearAlert();
    lastGoodData = null;
    els.results.hidden = true;
    els.text.focus();
  });
  els.text.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runExperiment();
  });

  // 打开页面即载入内置混合示例并自动运行，首屏即可看到完整对照。
  fetchExample()
    .then((data) => {
      applySample(data.sample);
      return runExperiment();
    })
    .catch((err) => showAlert(`加载示例失败：${err.message}`, "error"));
})();
