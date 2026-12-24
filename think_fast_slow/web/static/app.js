document.addEventListener("DOMContentLoaded", () => {
  // Navigation Tabs
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabPanes = document.querySelectorAll(".tab-pane");

  tabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      tabBtns.forEach(b => b.classList.remove("active"));
      tabPanes.forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      document.getElementById(target).classList.add("active");
      if (target === "observabilityTab") {
        loadTraces();
      }
    });
  });

  // Pattern Chips
  const patternChips = document.querySelectorAll(".pattern-chip");
  let selectedPattern = "P7";

  patternChips.forEach(chip => {
    chip.addEventListener("click", () => {
      patternChips.forEach(c => c.classList.remove("active"));
      chip.classList.add("active");
      selectedPattern = chip.dataset.pattern;
      updatePatternHelp(selectedPattern);
    });
  });

  // System 1 Provider Chips
  const providerChips = document.querySelectorAll(".provider-chip");
  let selectedProvider = "nemotron_ensemble";

  providerChips.forEach(chip => {
    chip.addEventListener("click", () => {
      providerChips.forEach(c => c.classList.remove("active"));
      chip.classList.add("active");
      selectedProvider = chip.dataset.provider;
      updateProviderHelp(selectedProvider);
    });
  });

  // System 2 Provider Chips
  const s2Chips = document.querySelectorAll(".s2-chip");
  let selectedS2 = "nemotron";

  s2Chips.forEach(chip => {
    chip.addEventListener("click", () => {
      s2Chips.forEach(c => c.classList.remove("active"));
      chip.classList.add("active");
      selectedS2 = chip.dataset.s2;
    });
  });

  function updateProviderHelp(pr) {
    const helpEl = document.getElementById("providerHelp");
    const desc = {
      nemotron_ensemble: "Dual System 1 Ensemble: NVIDIA Nemotron (Decision 8B / Local Nano 30B-A3B non-thinking) + Laya AI consensus gate.",
      nemotron: "NVIDIA Nemotron System 1: Uses local Nemotron-3-Nano-30B-A3B (enable_thinking=False) or NIM Nemotron 3.5 Decision 8B.",
      laya: "Laya AI: Open-source, open-weights decision model (Apache 2.0). Zero cloud cost, local execution.",
      jev: "TypeSafe Jev: Cloud decision model via single forward pass.",
      ensemble: "Dual System 1 Ensemble: Joint probability blending between Jev & Laya.",
    };
    if (helpEl) helpEl.textContent = desc[pr] || "";
  }

  function updatePatternHelp(p) {
    const helpEl = document.getElementById("patternHelp");
    const desc = {
      P1: "P1 Cascade: Default-interventionist LangGraph flow; deliberates with fixed budget when c < tau.",
      P2: "P2 Budgeted: Metacognitive EVC allocation B*(c, task) via LangGraph router.",
      P3: "P3 Disagreement Probe: Parallel-competitive. Runs B=0 non-thinking probe; deliberates only on conflict.",
      P4: "P4 Verifier: When System 2 overturns System 1, P4 guardrail audits the trace and reverts hallucinations.",
      P5: "P5 Blind-then-Reconcile: System 2 reasons blind, then audits its trace seeing (a1, c) in a second turn.",
      P6: "P6 Tiered: 0-token Dual-S1 conflict gate + Tiered System 2 + Verifier.",
      P7: "P7 Nemotron LangGraph: Dual-S1 (Nemotron + Laya) 0-token gate → EVC Router → Nemotron Nano/Super/Ultra → Safety 4B Verifier → Langfuse Score.",
    };
    if (helpEl) helpEl.textContent = desc[p] || "";
  }

  // Load Status
  function loadStatus() {
    fetch("/api/status")
      .then(r => r.json())
      .then(status => {
        const lgText = document.getElementById("lgText");
        const lfDot = document.getElementById("lfDot");
        const lfText = document.getElementById("lfText");
        const nemText = document.getElementById("nemText");

        if (lgText && status.langgraph) {
          lgText.textContent = `LangGraph: Active (${status.langgraph.checkpointer})`;
        }

        if (lfText && status.langfuse) {
          if (status.langfuse.live_configured) {
            lfDot.className = "status-dot";
            lfText.textContent = `Langfuse: Live Cloud (${status.langfuse.traces_recorded} traces)`;
          } else {
            lfDot.className = "status-dot secondary";
            lfText.textContent = `Langfuse: Local Telemetry (${status.langfuse.traces_recorded} traces)`;
          }
        }

        if (nemText && status.nemotron) {
          if (status.nemotron.local_server_online) {
            nemText.textContent = "Nemotron: Local Server Live";
          } else if (status.nemotron.nim_api_configured) {
            nemText.textContent = "Nemotron: NVIDIA NIM Live";
          } else if (status.nemotron.local_gguf_detected) {
            nemText.textContent = `Nemotron-3-Nano: Installed (${status.nemotron.local_gguf_size_gb} GB)`;
          } else {
            nemText.textContent = "Nemotron: Emulator Mode";
          }
        }
      })
      .catch(() => {});
  }
  loadStatus();

  // Load Nemotron Catalog & LangGraph Topology
  fetch("/api/nemotron/catalog")
    .then(r => r.json())
    .then(cat => {
      const banner = document.getElementById("nemotronLocalBanner");
      const tbody = document.getElementById("nemotronCatalogBody");
      if (banner) {
        const loc = cat.local_installation;
        banner.innerHTML = loc.gguf_detected
          ? `✅ <b>Local Nemotron Detected on PC:</b> <code>${loc.gguf_path}</code> (${loc.gguf_size_gb} GB) · NVIDIA NIM API Key: <b>${cat.nvidia_nim.api_key_configured ? "Configured" : "Not Set (Calibrated Fallback Active)"}</b>`
          : `Local GGUF not detected at default path · NVIDIA NIM API Key: <b>${cat.nvidia_nim.api_key_configured ? "Configured" : "Not Set"}</b>`;
      }
      if (tbody && cat.models) {
        tbody.innerHTML = "";
        cat.models.forEach(m => {
          const tr = document.createElement("tr");
          tr.innerHTML = `
            <td><span class="stage-badge" style="background: rgba(118,185,0,0.16); color: #a3e635;">${m.tier}</span></td>
            <td style="font-weight: 600; color: #fff;">${m.role}</td>
            <td style="font-family: var(--font-mono); color: var(--accent-cyan); font-size: 12px;">${m.model_id}</td>
            <td style="color: var(--text-muted); font-size: 12px;">${m.architecture}</td>
            <td>${m.installed_locally ? '<span class="badge-pass">INSTALLED LOCAL</span>' : '<span style="font-size:11px; color:var(--text-dim);">NIM / Cloud</span>'}</td>
          `;
          tbody.appendChild(tr);
        });
      }
    })
    .catch(() => {});

  fetch("/api/graph")
    .then(r => r.json())
    .then(topo => {
      const nodesBox = document.getElementById("graphNodesList");
      const mermaidBox = document.getElementById("mermaidSourceBox");
      if (nodesBox && topo.nodes) {
        nodesBox.innerHTML = "";
        topo.nodes.forEach(n => {
          const chip = document.createElement("span");
          chip.className = "path-node-chip";
          chip.textContent = n.id;
          chip.title = n.label;
          nodesBox.appendChild(chip);
        });
      }
      if (mermaidBox && topo.mermaid) {
        mermaidBox.textContent = topo.mermaid;
      }
    })
    .catch(() => {});

  function loadTraces() {
    fetch("/api/traces?limit=20")
      .then(r => r.json())
      .then(data => {
        const info = document.getElementById("langfuseModeInfo");
        const list = document.getElementById("tracesList");
        if (info && data.langfuse_status) {
          info.textContent = `Mode: ${data.langfuse_status.mode} · Recorded Traces: ${data.langfuse_status.traces_recorded} · Release: ${data.langfuse_status.release}`;
        }
        if (!list) return;
        if (!data.traces || data.traces.length === 0) {
          list.innerHTML = '<span style="font-size: 12px; color: var(--text-dim);">No traces recorded yet. Run a query in the Cognitive Controller tab.</span>';
          return;
        }
        list.innerHTML = "";
        data.traces.forEach(t => {
          const scoresStr = Object.entries(t.scores || {})
            .map(([k, v]) => `${k}=${v.value}`)
            .join(" · ");
          const card = document.createElement("div");
          card.className = "stage-card";
          card.style.padding = "12px 14px";
          card.innerHTML = `
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
              <b style="color:#fff; font-size:13px; font-family:var(--font-mono);">${t.name}</b>
              <span style="font-size:11px; font-family:var(--font-mono); color:var(--accent-emerald);">${t.latency_ms}ms · ${t.spans.length} spans</span>
            </div>
            <div style="font-size:11px; font-family:var(--font-mono); color:var(--accent-cyan); margin-bottom:4px;">
              Trace: ${t.trace_id.slice(0, 16)}… | Path: ${(t.graph_path || []).join(" → ")}
            </div>
            <div style="font-size:11px; color:var(--text-muted);">${scoresStr || "No scores"}</div>
          `;
          list.appendChild(card);
        });
      })
      .catch(() => {});
  }

  const refreshBtn = document.getElementById("refreshTracesBtn");
  if (refreshBtn) refreshBtn.addEventListener("click", loadTraces);

  // Load Domains
  fetch("/api/domains")
    .then(r => r.json())
    .then(data => renderDomainsGrid(data));

  function renderDomainsGrid(domains) {
    const container = document.getElementById("domainsGrid");
    if (!container) return;
    container.innerHTML = "";

    Object.entries(domains).forEach(([key, d]) => {
      const card = document.createElement("div");
      card.className = "domain-card";
      card.innerHTML = `
        <span class="domain-tag">${key.toUpperCase()}</span>
        <h3>${d.name}</h3>
        <p style="font-size: 13px; color: var(--text-muted); margin-bottom: 12px;">${d.system2_task}</p>
        <div style="font-size: 12px; color: var(--accent-rose); margin-bottom: 8px;"><b>Costly Error:</b> ${d.costly_error}</div>
        <div style="font-size: 12px; color: var(--accent-emerald);"><b>Fallback:</b> ${d.fallback_action}</div>
      `;
      card.addEventListener("click", () => {
        loadPresetQuery(d.sample_queries[0], key);
        document.querySelector('[data-tab="playgroundTab"]').click();
      });
      container.appendChild(card);
    });
  }

  function loadPresetQuery(q, domainKey) {
    if (!q) return;
    document.getElementById("queryText").value = q.text;
    document.getElementById("queryQuestion").value = q.question;
    document.getElementById("queryOptions").value = q.options.join(", ");
    document.getElementById("taskDomain").value = domainKey;
  }

  // Load Replications Data (Table 6, Table 9, and Table 13)
  fetch("/api/replications")
    .then(r => r.json())
    .then(data => {
      renderTable3(data.table_3);
      renderTable5(data.table_5);
      if (data.table_13) renderTable13(data.table_13);
    });

  function renderTable13(t13) {
    const bodyA = document.getElementById("table13aBody");
    const bodyB = document.getElementById("table13bBody");
    const summary = document.getElementById("table13Summary");
    if (bodyA && t13.table_13a_routing && t13.table_13a_routing.shares) {
      const sh = t13.table_13a_routing.shares;
      bodyA.innerHTML = ["ACT", "DELIBERATE", "GIVE_UP"].map(band => `
        <tr>
          <td style="font-weight: 600; color: #fff;">${band.toLowerCase()}</td>
          <td style="font-family: var(--font-mono); color: var(--accent-emerald);">${(sh[band].s1_right * 100).toFixed(1)}%</td>
          <td style="font-family: var(--font-mono); color: var(--accent-rose);">${(sh[band].s1_wrong * 100).toFixed(1)}%</td>
          <td style="font-family: var(--font-mono);">${(sh[band].total * 100).toFixed(1)}%</td>
        </tr>
      `).join("");
    }
    if (bodyB && t13.table_13b_who_is_right && t13.table_13b_who_is_right.shares_of_all) {
      const w = t13.table_13b_who_is_right;
      const sh = w.shares_of_all;
      bodyB.innerHTML = `
        <tr>
          <td style="font-weight: 600; color: #fff;">S1 right</td>
          <td style="font-family: var(--font-mono); color: var(--accent-emerald);">${(sh.both_right * 100).toFixed(1)}%</td>
          <td style="font-family: var(--font-mono); color: var(--accent-rose);">${(sh.broken * 100).toFixed(1)}% (broken)</td>
          <td style="font-family: var(--font-mono);">${(sh.s1_right_total * 100).toFixed(1)}%</td>
        </tr>
        <tr>
          <td style="font-weight: 600; color: #fff;">S1 wrong</td>
          <td style="font-family: var(--font-mono); color: var(--accent-cyan);">${(sh.fixed * 100).toFixed(1)}% (fixed)</td>
          <td style="font-family: var(--font-mono); color: var(--text-muted);">${(sh.both_wrong * 100).toFixed(1)}%</td>
          <td style="font-family: var(--font-mono);">${(sh.s1_wrong_total * 100).toFixed(1)}%</td>
        </tr>
      `;
      if (summary) {
        summary.textContent = `G(Z) = fixed − broken = +${(w.G_Z_fixed_minus_broken * 100).toFixed(2)} pts | M_Z = ${(w.M_Z * 100).toFixed(1)}% | W₂ = ${w.W2.toFixed(2)} | Act-band error = ${(t13.table_13a_routing.act_band_error_rate * 100).toFixed(1)}%`;
      }
    }
  }

  function renderTable3(rows) {
    const tbody = document.querySelector("#table3Body");
    if (!tbody || !rows) return;
    tbody.innerHTML = "";
    rows.forEach(r => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td style="font-weight: 600; color: #fff;">${r.curve}</td>
        <td style="font-family: var(--font-mono); color: var(--accent-emerald);">${r.act_c.toFixed(2)}</td>
        <td style="font-family: var(--font-mono); color: var(--accent-rose);">${r.give_up_c.toFixed(2)}</td>
        <td style="font-family: var(--font-mono);">${r.peak_B.toLocaleString()}</td>
        <td style="font-family: var(--font-mono);">${r.min_B_pos.toLocaleString()}</td>
        <td style="font-family: var(--font-mono); color: var(--accent-cyan);">${Math.round(r.kept * 100)}%</td>
      `;
      tbody.appendChild(tr);
    });
  }

  function renderTable5(rows) {
    const tbody = document.querySelector("#table5Body");
    if (!tbody || !rows) return;
    tbody.innerHTML = "";
    rows.forEach(r => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td style="font-weight: 600; color: #fff;">${r.policy}</td>
        <td style="font-family: var(--font-mono);">${r.act_share}</td>
        <td style="font-family: var(--font-mono);">${r.deliberate_share}</td>
        <td style="font-family: var(--font-mono);">${r.give_up_share}</td>
        <td style="font-family: var(--font-mono); color: var(--accent-cyan);">${r.tokens}</td>
        <td style="font-family: var(--font-mono); color: var(--accent-emerald); font-weight: 700;">${r.accuracy.toFixed(3)}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  // Execute Query Action
  const runBtn = document.getElementById("runQueryBtn");
  runBtn.addEventListener("click", () => {
    const text = document.getElementById("queryText").value.trim();
    const question = document.getElementById("queryQuestion").value.trim();
    const optionsRaw = document.getElementById("queryOptions").value.trim();
    const tau = parseFloat(document.getElementById("tauThreshold").value);
    const useMock = document.getElementById("useMockToggle").checked;
    const task = document.getElementById("taskDomain").value;

    if (!text || !question || !optionsRaw) {
      alert("Please fill in Text State, Question, and Options.");
      return;
    }

    const options = optionsRaw.split(",").map(o => o.trim()).filter(Boolean);

    runBtn.disabled = true;
    runBtn.innerHTML = `<span class="status-dot"></span> Executing LangGraph Workflow...`;

    fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        question,
        options,
        pattern: selectedPattern,
        system1_provider: selectedProvider,
        system2_provider: selectedS2,
        tau,
        use_mock: useMock,
        task,
        probe: selectedPattern === "P3",
        reconcile: selectedPattern === "P5",
        verify: selectedPattern === "P4" || selectedPattern === "P6" || selectedPattern === "P7",
      }),
    })
      .then(r => r.json())
      .then(res => {
        renderPipelineResults(res);
        loadStatus();
      })
      .catch(err => {
        alert("Error executing query: " + err.message);
      })
      .finally(() => {
        runBtn.disabled = false;
        runBtn.innerHTML = `⚡ Execute LangGraph Workflow`;
      });
  });

  function renderPipelineResults(res) {
    // LangGraph Path & Langfuse Trace
    const chipsContainer = document.getElementById("graphPathChips");
    const traceBadge = document.getElementById("traceBadge");
    if (chipsContainer && res.langgraph && res.langgraph.graph_path) {
      chipsContainer.innerHTML = "";
      res.langgraph.graph_path.forEach((node, idx) => {
        const span = document.createElement("span");
        span.className = "path-node-chip active";
        span.textContent = node;
        chipsContainer.appendChild(span);
        if (idx < res.langgraph.graph_path.length - 1) {
          const arr = document.createElement("span");
          arr.style.color = "var(--text-dim)";
          arr.textContent = "→";
          chipsContainer.appendChild(arr);
        }
      });
    }
    if (traceBadge && res.langfuse) {
      traceBadge.textContent = `Langfuse Trace: ${(res.langfuse.trace_id || "").slice(0, 14)}…`;
    }

    // Stage 1 Dynamic Branding
    const s1StageBadge = document.getElementById("s1StageBadge");
    const prov = (res.system1.provider || selectedProvider).toLowerCase();
    if (s1StageBadge) {
      if (prov.includes("nemotron")) {
        s1StageBadge.textContent = `Stage 1 · NVIDIA Nemotron (${res.system1.model || prov})`;
        s1StageBadge.style.background = "rgba(118, 185, 0, 0.16)";
        s1StageBadge.style.color = "#a3e635";
      } else if (prov === "laya") {
        s1StageBadge.textContent = "Stage 1 · Fast Decision (Laya AI Open-Source)";
        s1StageBadge.style.background = "rgba(52, 211, 153, 0.15)";
        s1StageBadge.style.color = "var(--accent-emerald)";
      } else if (prov.includes("ensemble")) {
        s1StageBadge.textContent = "Stage 1 · Dual Ensemble (Jev + Laya)";
        s1StageBadge.style.background = "rgba(129, 140, 248, 0.15)";
        s1StageBadge.style.color = "var(--accent-indigo)";
      } else {
        s1StageBadge.textContent = "Stage 1 · Fast Heuristic (TypeSafe Jev)";
        s1StageBadge.style.background = "rgba(56, 189, 248, 0.15)";
        s1StageBadge.style.color = "var(--accent-cyan)";
      }
    }

    document.getElementById("s1Choice").textContent = res.system1.action;
    document.getElementById("s1Conf").textContent = `${Math.round(res.system1.confidence * 100)}%`;
    document.getElementById("s1Latency").textContent = `${res.system1.latency.toFixed(3)}s`;

    const s1ProbList = document.getElementById("s1ProbList");
    s1ProbList.innerHTML = "";
    Object.entries(res.system1.probabilities).forEach(([opt, p]) => {
      const pct = Math.round(p * 100);
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <div class="prob-label" title="${opt}">${opt}</div>
        <div class="prob-bar-bg">
          <div class="prob-bar-fill" style="width: ${pct}%;"></div>
        </div>
        <div class="prob-pct">${pct}%</div>
      `;
      s1ProbList.appendChild(row);
    });

    // Stage 2 Metacognitive Control
    const bandBadge = document.getElementById("decisionBandBadge");
    bandBadge.textContent = res.band;
    bandBadge.className = "band-indicator";
    if (res.band === "ACT") bandBadge.classList.add("band-act");
    else if (res.band === "DELIBERATE") bandBadge.classList.add("band-deliberate");
    else bandBadge.classList.add("band-give-up");

    document.getElementById("execMode").textContent = res.mode;
    document.getElementById("tokensSpent").textContent = res.tokens_spent;
    document.getElementById("totalLatency").textContent = `${res.total_latency.toFixed(3)}s`;

    // Stage 3 System 2 Deliberation
    const s2Choice = document.getElementById("s2Choice");
    const s2Trace = document.getElementById("s2Trace");
    const s2Badge = document.getElementById("s2StageBadge");
    const conformalEl = document.getElementById("conformalSet");

    if (res.system2) {
      if (s2Badge) {
        s2Badge.textContent = `Stage 3 · System 2 (${res.system2.model || res.system2.mode})`;
      }
      s2Choice.textContent = `${res.system2.action} (${res.system2.mode})`;
      s2Trace.textContent = res.system2.reasoning_trace || "[No reasoning trace generated]";
    } else {
      if (s2Badge) {
        s2Badge.textContent = "Stage 3 · System 2 (Bypassed · Law of Least Effort)";
      }
      s2Choice.textContent = "[Not invoked - Heuristic Act]";
      s2Trace.textContent = `Law of Least Effort: System 1 confidence (${res.system1.confidence}) >= tau (${document.getElementById("tauThreshold").value}). Immediate heuristic release via LangGraph act_release node.`;
    }

    if (res.conformal_set) {
      conformalEl.textContent = `{ ${res.conformal_set.join(", ")} }`;
    }

    document.getElementById("finalReleasedAction").textContent = res.action;
  }

  // Run Evaluation Suite Action
  const evalBtn = document.getElementById("runEvalBtn");
  if (evalBtn) {
    evalBtn.addEventListener("click", () => {
      evalBtn.disabled = true;
      evalBtn.textContent = "Running LangGraph + Langfuse Evaluation...";

      fetch(`/api/evaluate?samples=20&system1_provider=${encodeURIComponent(selectedProvider)}&system2_provider=${encodeURIComponent(selectedS2)}`, { method: "POST" })
        .then(r => r.json())
        .then(res => {
          renderEvaluationResults(res);
          loadStatus();
        })
        .finally(() => {
          evalBtn.disabled = false;
          evalBtn.textContent = "Run Full Evaluation Suite";
        });
    });
  }

  function renderEvaluationResults(res) {
    const listEl = document.getElementById("hypothesesList");
    if (!listEl) return;
    listEl.innerHTML = "";

    res.hypotheses.forEach(h => {
      const card = document.createElement("div");
      card.className = "glass-card";
      card.style.padding = "16px";
      card.style.marginBottom = "12px";

      const isPass = !h.falsified;
      const badgeClass = isPass ? "badge-pass" : "badge-fail";
      const statusText = isPass ? "VERIFIED (SUPPORTED)" : "FALSIFIED";

      card.innerHTML = `
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
          <b style="color: #fff; font-size: 15px;">${h.id}: ${h.description}</b>
          <span class="${badgeClass}">${statusText}</span>
        </div>
        <div style="font-size: 12px; color: var(--text-muted); margin-bottom: 4px;">Falsification criterion: <i>${h.falsification_criteria}</i></div>
        <div style="font-size: 12px; font-family: var(--font-mono); color: var(--accent-cyan);">${h.metric_value}</div>
      `;
      listEl.appendChild(card);
    });

    const esc = res.escalation_identity;
    document.getElementById("escIdentityDiff").textContent = `${esc.diff_machine_precision} (Precision Holds: ${esc.identity_holds})`;
    document.getElementById("escMZ").textContent = esc.M_Z.toFixed(3);
    document.getElementById("escWinMargin").textContent = (esc.win_margin || 0).toFixed(3);

    const decomp = res.paired_decomposition;
    document.getElementById("decompDiff").textContent = `${decomp.diff_machine_precision} (Precision Holds: ${decomp.identity_holds})`;
    document.getElementById("decompStableZero").textContent = `${decomp.stable_contribution_zero}`;
    document.getElementById("decompAnchorShare").textContent = `${(decomp.shares.anchor * 100).toFixed(1)}%`;
  }
});
