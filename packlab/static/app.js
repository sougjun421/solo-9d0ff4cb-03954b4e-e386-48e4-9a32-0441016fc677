/* 拼接组批试验台前端：收集输入 -> POST /api/run -> 渲染对照结果。 */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const els = {
    text: $("seqText"),
    cap: $("capInput"),
    vocab: $("vocabInput"),
    lr: $("lrInput"),
    seed: $("seedInput"),
    runBtn: $("runBtn"),
    sampleBtn: $("sampleBtn"),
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
    statDiff: $("statDiff"),
    statDiffBadge: $("statDiffBadge"),
    planWrap: $("planWrap"),
    scoreBars: $("scoreBars"),
    scoreTbody: $("scoreTbody"),
    equivTbody: $("equivTbody"),
    lossTbody: $("lossTbody"),
    archBox: $("archBox"),
    boundaryBox: $("boundaryBox"),
  };

  const SEG_COLORS = 12;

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

  function showAlert(message, kind) {
    els.alertBox.hidden = false;
    els.alertBox.className = `alert alert-${kind || "error"}`;
    els.alertBox.textContent = message;
  }

  function clearAlert() {
    els.alertBox.hidden = true;
    els.alertBox.textContent = "";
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
    clearAlert();
  }

  function fillSample(kind) {
    return fetchExample()
      .then((data) => applySample(kind === "overcap" ? data.overcap_sample : data.sample))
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
        `<span class="verdict-detail">两条路径从同一初始权重出发、损失口径相同、整组各只更新一次；差异仅来自稠密矩阵的浮点舍入。</span>`;
    } else {
      els.verdict.className = "verdict verdict-fail";
      els.verdict.innerHTML =
        `<span>❌ 更新不一致：最大绝对差 <code>${fmtSci(diff)}</code> ≥ 容差 <code>${tol}</code>，请检查掩码与损失归一化。</span>`;
    }
  }

  function renderStats(data) {
    const cmp = data.comparison;
    els.statDocs.textContent = fmtInt(data.documents.length);
    els.statPred.textContent = fmtInt(data.methods.per_doc.n_predict);
    els.statRows.textContent = fmtInt(data.packing.num_rows);
    els.statTail.textContent =
      `· 尾批 ${data.packing.tail_row_length}/${data.packing.cap} 词元`;
    els.statDiff.textContent = fmtSci(cmp.headline_max_abs_diff);
    els.statDiffBadge.innerHTML = cmp.within_tolerance
      ? `<span class="pill pill-pass">通过浮点误差核对</span>`
      : `<span class="pill pill-fail">超出容差</span>`;
  }

  function renderPlan(data) {
    const cap = data.packing.cap;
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
        return (
          `<div class="plan-row">
             <div class="plan-row-head">
               <span class="plan-row-title">微批 ${row.row_index + 1}（输入行 ${row.row_index + 1}）</span>
               ${tailTag}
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
    const paddedRaw = counts.padded.computed_qk_entries;

    // 柱状图
    els.scoreBars.innerHTML = order
      .map((m) => {
        const raw = counts[m].computed_qk_entries;
        const width = maxRaw > 0 ? Math.max((raw / maxRaw) * 100, raw > 0 ? 1.2 : 0) : 0;
        return (
          `<div class="bar-row">
             <div class="bar-label">${meta[m].name}</div>
             <div class="bar-track"><div class="bar-fill ${meta[m].cls}" style="width:${width}%"></div></div>
             <div class="bar-value">${fmtInt(raw)} 分</div>
           </div>`
        );
      })
      .join("");

    // 表格
    els.scoreTbody.innerHTML = order
      .map((m) => {
        const c = counts[m];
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
          const pct = paddedRaw > 0 ? ((c.computed_qk_entries - paddedRaw) / paddedRaw) * 100 : 0;
          const cls = pct < 0 ? "good" : "bad";
          rel = `<span class="${cls}">${pct < 0 ? "少算 " : "多算 "}${fmtPct(Math.abs(pct))} 实算元素</span>`;
        }
        return (
          `<tr>
             <td><div class="method-name">${meta[m].name}</div><div class="method-desc">${meta[m].desc}</div></td>
             <td class="num">${escapeHtml(struct)}</td>
             <td class="num"><b>${fmtInt(c.computed_qk_entries)}</b></td>
             <td class="num">${fmtInt(c.surviving_pairs)}</td>
             <td class="num muted-cell">${fmtInt(c.masked_entries)}</td>
             <td class="num">${rel}</td>
           </tr>`
        );
      })
      .join("");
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
    renderEquivalence(data);
    renderBoundary(data);
    els.results.scrollIntoView({ behavior: "smooth", block: "start" });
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
        showAlert(data.error || `请求失败（HTTP ${resp.status}）`, "error");
        els.results.hidden = true;
        return;
      }
      renderResult(data);
    } catch (err) {
      showAlert(`请求后端失败：${err.message}。请确认 Flask 服务已启动。`, "error");
    } finally {
      setLoading(false);
    }
  }

  // ------------------------------------------------------------------ events
  els.runBtn.addEventListener("click", runExperiment);
  els.sampleBtn.addEventListener("click", () => fillSample("sample"));
  els.overcapBtn.addEventListener("click", () => {
    // 超限示例填入后直接运行，让用户立刻看到“调大上限”提示。
    fillSample("overcap").then(() => runExperiment());
  });
  els.clearBtn.addEventListener("click", () => {
    els.text.value = "";
    clearAlert();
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
