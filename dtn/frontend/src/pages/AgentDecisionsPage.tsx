import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  getExperimentGroup,
  getSupervisorRun,
  getSupervisorRunCommands,
  listSupervisorRuns,
  type ExperimentGroup,
  type ExperimentResults,
  type NASArchitectureLayer,
  type SupervisorCommand,
  type SupervisorRun,
  type TopologyCandidate,
} from "../api/client";
import LayeredArchitectureView from "../components/LayeredArchitectureView";
import { layersFromNASArchitecture } from "../components/architecture";
import {
  commandJson,
  deriveAgentActions,
  edgeIn,
  edgePairs,
  nodeLabel,
  topologyEdges,
  workerNodes,
  type ActionOutcome,
  type AgentAction,
  type Configuration,
  type Edge,
  type ModuleKind,
} from "../lib/agentDecisions";

interface AgentDecisionsPageProps {
  token: string;
  active: boolean;
  results: ExperimentResults | null;
}

const ACTIVE_STATUSES = new Set(["queued", "running", "stopping"]);

const STEP_TITLES: Record<string, string> = {
  optimize_topology: "Topology optimization",
  learn_topology: "Learned topology (APG)",
  run_nas: "Architecture search (NAS)",
  run_hpo: "Hyperparameter tuning",
  optimize_aggregation: "Aggregation optimization",
  optimize_sync: "Synchronization optimization",
  prune_model: "Pruning + fine-tune",
  train_final: "Final DFL training",
  continue_training: "Continued DFL training",
};
const TOPOLOGY_NAMES: Record<string, string> = {
  directed_ring: "Directed ring",
  ring: "Directed ring",
  bidirectional_ring: "Bidirectional ring",
  mesh: "Mesh",
  chain: "Chain",
  star: "Star",
  learned: "Learned (APG)",
};
const AGGREGATION_NAMES: Record<string, string> = {
  fedavg: "FedAvg",
  uniform: "Uniform average",
  metropolis: "Metropolis–Hastings",
  trimmed_mean: "Trimmed mean",
};
const SYNC_NAMES: Record<string, string> = {
  sync: "Synchronous",
  semi_sync: "Semi-synchronous",
  async: "Asynchronous",
};
const SOURCE_NAMES: Record<string, string> = {
  slm: "SLM",
  slm_text: "SLM (text)",
  slm_repaired: "SLM after repair",
  fallback: "Fallback policy",
  rule: "Rule",
};
const OUTCOME_NAMES: Record<ActionOutcome, string> = {
  kept: "Kept",
  reverted: "Reverted",
  not_kept: "Not better — not used",
  applied: "Applied",
  failed: "Failed",
  pending: "Measuring…",
};
const DATASET_NAMES: Record<string, string> = {
  mnist: "MNIST",
  fashion_mnist: "Fashion-MNIST",
  femnist: "FEMNIST",
  cifar10: "CIFAR-10",
};

/** Every action the agent selected, with the configuration before and after it. */
export default function AgentDecisionsPage({ token, active, results }: AgentDecisionsPageProps) {
  const [runs, setRuns] = useState<SupervisorRun[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [run, setRun] = useState<SupervisorRun | null>(null);
  const [commands, setCommands] = useState<SupervisorCommand[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const shownId = selectedId ?? runs[0]?.id ?? null;
  const running = run ? ACTIVE_STATUSES.has(run.status) : false;

  const refresh = useCallback(async () => {
    try {
      const nextRuns = await listSupervisorRuns(token);
      setRuns(nextRuns);
      const id = selectedId ?? nextRuns[0]?.id ?? null;
      setRun(id ? await getSupervisorRun(token, id) : null);
      // An older backend has no commands endpoint; the cards then show no commands.
      setCommands(id ? await getSupervisorRunCommands(token, id).catch(() => []) : []);
      setError("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load supervisor runs.");
    } finally {
      setLoading(false);
    }
  }, [token, selectedId]);

  useEffect(() => {
    if (!active) return;
    // Polling an external API; state updates happen after the request resolves.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void refresh();
    if (!running) return;
    const timer = window.setInterval(() => void refresh(), 15000);
    return () => window.clearInterval(timer);
  }, [active, refresh, running]);

  // The dashboard only keeps the newest master groups; fetch this run's own groups once
  // each (sequentially: the master is on Wi-Fi) for layer lists and sweep candidates.
  const [fetched, setFetched] = useState<Map<string, ExperimentGroup | null>>(new Map());
  const requested = useRef(new Set<string>());
  useEffect(() => {
    if (!active || !run) return;
    const known = new Set((results?.groups ?? []).map((group) => group.group_id));
    const wanted = (run.state?.experiments ?? [])
      .filter((item) => item.status === "completed" || item.step === "baseline_training")
      .map((item) => item.group_id)
      .filter((id) => id && !known.has(id) && !requested.current.has(id));
    if (wanted.length === 0) return;
    wanted.forEach((id) => requested.current.add(id));
    let cancelled = false;
    void (async () => {
      for (const [index, id] of wanted.entries()) {
        if (cancelled) {
          // Let the next run of this effect fetch what this one did not reach.
          wanted.slice(index).forEach((rest) => requested.current.delete(rest));
          return;
        }
        let group: ExperimentGroup | null = null;
        try {
          group = await getExperimentGroup(token, id);
        } catch {
          requested.current.delete(id);
          continue;
        }
        setFetched((current) => new Map(current).set(id, group));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [active, run, results, token]);
  const groups = useMemo(() => {
    const merged = new Map<string, ExperimentGroup>();
    for (const group of fetched.values()) if (group) merged.set(group.group_id, group);
    for (const group of results?.groups ?? []) merged.set(group.group_id, group);
    return [...merged.values()];
  }, [fetched, results]);

  const actions = useMemo(() => (run ? deriveAgentActions(run, groups, commands) : []), [run, groups, commands]);
  const nodes = useMemo(() => workerNodes(actions, run?.state?.experiments ?? []), [actions, run]);
  const baseline = run?.state?.experiments?.find((item) => item.step === "baseline_training");

  return (
    <section className="content decisions-page">
      <div className="page-heading">
        <div>
          <span className="eyebrow">AGENTIC MODE</span>
          <h1>Agent Decisions</h1>
          <p>
            Each action the agent selected, in order. Every card shows the configuration before the
            step and the one the step proposed, and whether its equal-budget measurement kept or
            reverted the change.
          </p>
        </div>
        {runs.length > 0 && (
          <label className="decisions-run-select">
            Supervisor run
            <select value={shownId ?? ""} onChange={(event) => setSelectedId(event.target.value || null)}>
              {runs.map((item) => (
                <option key={item.id} value={item.id}>
                  {runLabel(item)}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      {error && <div className="assistant-error" role="alert">{error}</div>}
      {loading && runs.length === 0 && <p role="status">Loading agent decisions…</p>}
      {!loading && runs.length === 0 && !error && <p className="decisions-empty">No supervisor run yet. Start one on the Agent Supervisor page.</p>}

      {run && (
        <>
          <RunStrip run={run} actions={actions} baselineAccuracy={baseline?.validation_accuracy ?? null} />
          {actions.length === 0 ? (
            <p className="decisions-empty">The agent has not selected an improvement step in this run yet.</p>
          ) : (
            <ol className="decisions-list">
              {actions.map((action) => (
                <li key={`${action.index}-${action.experiment.group_id}`} id={`decision-${action.index}`}>
                  <ActionCard action={action} nodes={nodes} />
                </li>
              ))}
            </ol>
          )}
        </>
      )}
    </section>
  );
}

function runLabel(run: SupervisorRun): string {
  const dataset = DATASET_NAMES[run.goal.dataset] ?? run.goal.dataset;
  const split = run.goal.dataset_split.replace("dirichlet_a0", "α 0.");
  const date = new Date(run.created_at).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  return `${dataset} · ${split} · seed ${run.goal.seed ?? "–"} · ${date} · ${run.status}`;
}

function RunStrip({ run, actions, baselineAccuracy }: { run: SupervisorRun; actions: AgentAction[]; baselineAccuracy: number | null }) {
  const best = run.state?.best?.validation_accuracy ?? null;
  const kept = actions.filter((action) => action.outcome === "kept").length;
  const reverted = actions.filter((action) => action.outcome === "reverted").length;
  return (
    <div className="decisions-strip">
      <div className="decisions-strip-metrics">
        <Metric label="Dataset" value={`${DATASET_NAMES[run.goal.dataset] ?? run.goal.dataset} · ${run.goal.dataset_split}`} />
        <Metric label="Mode" value={run.goal.measure_each_step ? "Fair (each step measured)" : "Limited budget"} />
        <Metric label="Actions selected" value={`${actions.length} (${kept} kept, ${reverted} reverted)`} />
        <Metric label="Baseline → best" value={`${percent(baselineAccuracy)} → ${percent(best)}`} />
      </div>
      <nav className="decisions-flow" aria-label="Action sequence">
        {actions.map((action) => (
          <a key={action.index} href={`#decision-${action.index}`} className={`decisions-chip ${action.outcome}`}>
            <span>{action.index}</span>
            {STEP_TITLES[action.step] ?? action.step}
          </a>
        ))}
      </nav>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="decisions-metric">
      <small>{label}</small>
      <strong>{value}</strong>
    </div>
  );
}

function ActionCard({ action, nodes }: { action: AgentAction; nodes: string[] }) {
  return (
    <article className={`decision-card ${action.outcome}`} aria-label={`Action ${action.index}: ${STEP_TITLES[action.step] ?? action.step}`}>
      <header className="decision-card-header">
        <div>
          <span className="decision-index">Action {action.index}</span>
          <h2>{STEP_TITLES[action.step] ?? action.step}</h2>
        </div>
        <div className="decision-badges">
          {action.source && (
            <span className="decision-source" title={action.model ? `Answered by ${action.model}` : undefined}>
              Selected by {SOURCE_NAMES[action.source] ?? action.source}
              {action.model ? ` · ${action.model}` : ""}
            </span>
          )}
          <span className={`decision-outcome ${action.outcome}`}>{OUTCOME_NAMES[action.outcome]}</span>
        </div>
      </header>
      {action.rationale && <blockquote className="decision-rationale">“{action.rationale}”</blockquote>}
      <div className={`decision-compare ${action.module === "architecture" || action.module === "pruning" ? "stacked" : ""}`}>
        <section className="decision-side before" aria-label="Before">
          <h3>Before</h3>
          <ModuleView action={action} side="before" nodes={nodes} />
        </section>
        <div className="decision-arrow" aria-hidden="true">→</div>
        <section className="decision-side after" aria-label="After">
          <h3>{action.outcome === "reverted" ? "Proposed (reverted)" : "After"}</h3>
          <ModuleView action={action} side="after" nodes={nodes} />
        </section>
      </div>
      {unchangedNote(action) && <p className="decision-unchanged">{unchangedNote(action)}</p>}
      {(action.module === "topology" || action.module === "learned_topology") && <TopologyLegend />}
      <AccuracyCompare action={action} />
      {action.module === "architecture" && <ArchitectureDiff before={action.before} after={action.after} />}
      {action.module === "architecture" && <NasSelection group={action.group} />}
      {(action.module === "aggregation" || action.module === "sync" || action.module === "topology") && (
        <SweepScorecard group={action.group} module={action.module} before={action.before} after={action.after} />
      )}
      {action.module === "hyperparameters" && <HpoChart group={action.group} before={action.before.hyperparameters} after={action.after.hyperparameters} />}
      <Candidates group={action.group} step={action.step} />
      <CommandList title="Commands the agent sent to run this step" commands={action.commands} />
      {action.measurementCommands.length > 0 && (
        <CommandList title="Commands for the equal-budget measurement" commands={action.measurementCommands} collapsed />
      )}
    </article>
  );
}

function unchangedNote(action: AgentAction): string | null {
  const key = { topology: "topology", aggregation: "aggregation", sync: "sync_mode" }[action.module as string] as keyof Configuration | undefined;
  if (!key || action.outcome === "failed" || action.before[key] !== action.after[key]) return null;
  return "No change proposed: the sweep's best setting is the one already in use, so the measurement only re-trains the same configuration.";
}

function TopologyLegend() {
  return (
    <div className="decision-legend" aria-label="Link legend">
      <span><i className="same" />link in both graphs</span>
      <span><i className="added" />link added by this step</span>
      <span><i className="removed" />link removed by this step</span>
    </div>
  );
}

function ModuleView({ action, side, nodes }: { action: AgentAction; side: "before" | "after"; nodes: string[] }) {
  const config = action[side];
  const other = side === "before" ? action.after : action.before;
  switch (action.module) {
    case "topology":
    case "learned_topology":
      return (
        <>
          <TopologyGraph config={config} other={other} side={side} nodes={nodes} />
          <p className="decision-caption">{TOPOLOGY_NAMES[config.topology] ?? config.topology} · {topologyEdges(config.topology, nodes, config.senders).length} links</p>
        </>
      );
    case "aggregation":
      return <AggregationDiagram rule={config.aggregation} changed={config.aggregation !== other.aggregation} />;
    case "sync":
      return <SyncDiagram mode={config.sync_mode} changed={config.sync_mode !== other.sync_mode} />;
    case "architecture":
      return <ArchitectureView config={config} other={other} />;
    case "hyperparameters":
      return <HyperparameterView config={config} other={other} />;
    case "pruning":
      return <ArchitectureView config={config} other={other} reference={action.before.parameter_count} />;
    default:
      return <TrainingView config={config} />;
  }
}

/* ------------------------------------------------------------------ topology */

function TopologyGraph({ config, other, side, nodes }: { config: Configuration; other: Configuration; side: "before" | "after"; nodes: string[] }) {
  const size = 220;
  const center = size / 2;
  const radius = 82;
  const position = new Map(
    nodes.map((name, index) => {
      const angle = (2 * Math.PI * index) / nodes.length - Math.PI / 2;
      return [name, { x: center + radius * Math.cos(angle), y: center + radius * Math.sin(angle) }];
    }),
  );
  const edges = topologyEdges(config.topology, nodes, config.senders);
  const otherPairs = edgePairs(topologyEdges(other.topology, nodes, other.senders));
  const sameGraph = config.topology === other.topology && config.topology !== "learned";
  const classOf = (edge: Edge) => {
    if (sameGraph || edgeIn(edge, otherPairs)) return "same";
    return side === "after" ? "added" : "removed";
  };
  const markerId = `arrow-${side}-${config.topology}`;
  return (
    <svg className="decision-topology" viewBox={`0 0 ${size} ${size}`} role="img" aria-label={`${TOPOLOGY_NAMES[config.topology] ?? config.topology} topology`}>
      <defs>
        {["same", "added", "removed"].map((kind) => (
          <marker key={kind} id={`${markerId}-${kind}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 10 5 0 10z" className={`edge-head ${kind}`} />
          </marker>
        ))}
      </defs>
      {edges.map((edge) => {
        const from = position.get(edge.from);
        const to = position.get(edge.to);
        if (!from || !to) return null;
        // Stop short of the node circle so the arrowhead stays visible.
        const dx = to.x - from.x;
        const dy = to.y - from.y;
        const length = Math.hypot(dx, dy) || 1;
        const trim = 13;
        const kind = classOf(edge);
        return (
          <line
            key={`${edge.from}-${edge.to}`}
            className={`edge ${kind}`}
            x1={from.x + (dx / length) * trim}
            y1={from.y + (dy / length) * trim}
            x2={to.x - (dx / length) * trim}
            y2={to.y - (dy / length) * trim}
            markerEnd={edge.directed ? `url(#${markerId}-${kind})` : undefined}
          />
        );
      })}
      {nodes.map((name, index) => {
        const point = position.get(name)!;
        return (
          <g key={name} className="node">
            <circle cx={point.x} cy={point.y} r={11} />
            <text x={point.x} y={point.y + 3.5} textAnchor="middle">{nodeLabel(name, index)}</text>
            <title>{name}</title>
          </g>
        );
      })}
    </svg>
  );
}

/* ------------------------------------------------------------------ aggregation */

const AGGREGATION_WEIGHTS: Record<string, { weights: number[]; trimmed?: number[]; note: string }> = {
  fedavg: { weights: [0.38, 0.27, 0.2, 0.15], note: "Each peer model is weighted by its number of training samples." },
  uniform: { weights: [0.25, 0.25, 0.25, 0.25], note: "Every received model gets the same weight." },
  metropolis: { weights: [0.31, 0.26, 0.23, 0.2], note: "Weights from node degrees (1 / (1 + max degree)); stable on sparse graphs." },
  trimmed_mean: { weights: [0, 0.5, 0.5, 0], trimmed: [0, 3], note: "Per parameter, the highest and lowest values are dropped before averaging." },
};

function AggregationDiagram({ rule, changed }: { rule: string; changed: boolean }) {
  const spec = AGGREGATION_WEIGHTS[rule] ?? { weights: [0.25, 0.25, 0.25, 0.25], note: "" };
  // One worker (centre) merges the models it received from four peers; line width = weight.
  const peers = [
    { x: 46, y: 34 },
    { x: 254, y: 34 },
    { x: 46, y: 146 },
    { x: 254, y: 146 },
  ];
  const centre = { x: 150, y: 90 };
  return (
    <div className={`decision-module ${changed ? "changed" : ""}`}>
      <strong className="decision-module-name">{AGGREGATION_NAMES[rule] ?? rule}</strong>
      <svg className="decision-diagram agg-hub" viewBox="0 0 300 180" role="img" aria-label={`${AGGREGATION_NAMES[rule] ?? rule}: how a worker weights the models of four peers`}>
        {spec.weights.map((weight, index) => {
          const peer = peers[index];
          const trimmed = spec.trimmed?.includes(index);
          const midX = (peer.x + centre.x) / 2;
          const midY = (peer.y + centre.y) / 2;
          return (
            <g key={index} className={trimmed ? "trimmed" : ""}>
              <line x1={peer.x} y1={peer.y} x2={centre.x} y2={centre.y} className="agg-link" strokeWidth={trimmed ? 1.5 : 2 + weight * 22} />
              <rect x={midX - 22} y={midY - 9} width="44" height="18" rx="9" className="agg-chip" />
              <text x={midX} y={midY + 4} textAnchor="middle" className="agg-value">{trimmed ? "dropped" : weight.toFixed(2)}</text>
              <circle cx={peer.x} cy={peer.y} r="17" className="agg-peer" />
              <text x={peer.x} y={peer.y + 4} textAnchor="middle" className="agg-peer-label">P{index + 1}</text>
            </g>
          );
        })}
        <circle cx={centre.x} cy={centre.y} r="25" className="agg-centre" />
        <text x={centre.x} y={centre.y - 2} textAnchor="middle" className="agg-centre-label">merged</text>
        <text x={centre.x} y={centre.y + 10} textAnchor="middle" className="agg-centre-label">model</text>
      </svg>
      <p className="decision-caption">{spec.note} Weights are illustrative.</p>
    </div>
  );
}

/* ------------------------------------------------------------------ synchronization */

const SYNC_LANES = [
  { train: 70, label: "Worker A" },
  { train: 105, label: "Worker B" },
  { train: 150, label: "Worker C (slow)" },
];

function SyncDiagram({ mode, changed }: { mode: string; changed: boolean }) {
  const deadline = 120;
  const slowest = Math.max(...SYNC_LANES.map((lane) => lane.train));
  const notes: Record<string, string> = {
    sync: "Every worker waits for the slowest peer before exchanging models.",
    semi_sync: "Workers wait until a deadline; a peer that is later is skipped for that round.",
    async: "Each worker exchanges as soon as it finishes, with whatever models have arrived.",
  };
  return (
    <div className={`decision-module ${changed ? "changed" : ""}`}>
      <strong className="decision-module-name">{SYNC_NAMES[mode] ?? mode}</strong>
      <svg className="decision-diagram sync-timeline" viewBox="0 0 220 120" role="img" aria-label={`${SYNC_NAMES[mode] ?? mode} round timeline of three workers`}>
        {SYNC_LANES.map((lane, index) => {
          const y = 14 + index * 32;
          const late = mode === "semi_sync" && lane.train > deadline;
          const exchange = mode === "sync" ? slowest : mode === "semi_sync" ? deadline : lane.train;
          const waits = late ? 0 : exchange - lane.train;
          return (
            <g key={lane.label}>
              <text x="2" y={y + 13} className="sync-label">{lane.label.split(" ")[1]}</text>
              <rect x="20" y={y} width={lane.train} height="16" rx="3" className={`sync-train ${late ? "late" : ""}`} />
              {waits > 0 && <rect x={20 + lane.train} y={y} width={waits} height="16" rx="3" className="sync-wait" />}
              {!late && <circle cx={20 + exchange} cy={y + 8} r="4" className="sync-exchange" />}
              {late && <text x={24 + lane.train} y={y + 12} className="sync-label">skipped</text>}
            </g>
          );
        })}
        {mode === "sync" && <line x1={20 + slowest} x2={20 + slowest} y1="6" y2="106" className="sync-barrier" />}
        {mode === "semi_sync" && <line x1={20 + deadline} x2={20 + deadline} y1="6" y2="106" className="sync-barrier" />}
        <rect x="20" y="110" width="10" height="8" rx="2" className="sync-train" />
        <text x="33" y="117" className="sync-label">train</text>
        <rect x="62" y="110" width="10" height="8" rx="2" className="sync-wait" />
        <text x="75" y="117" className="sync-label">wait</text>
        <circle cx="108" cy="114" r="4" className="sync-exchange" />
        <text x="115" y="117" className="sync-label">exchange</text>
        {mode !== "async" && <text x="165" y="117" className="sync-label">| {mode === "sync" ? "barrier" : "deadline"}</text>}
      </svg>
      <p className="decision-caption">{notes[mode] ?? ""} Timeline is illustrative.</p>
    </div>
  );
}

/* ------------------------------------------------------------------ architecture & HPO */

/** What makes two layer lists the same model: each layer's type and size settings. */
function layerSignature(layers: NASArchitectureLayer[]): string {
  return layers
    .map((layer) => [layer.type, layer.filters, layer.kernel_size, layer.pool_size, layer.units, layer.rate, layer.embed_dim, layer.num_heads, layer.ff_dim].join(":"))
    .join("|");
}

const REWARD_PARTS: Array<{ key: string; label: string; color: string }> = [
  { key: "quality", label: "Accuracy (quality)", color: "#0d717b" },
  { key: "learning_speed", label: "Learning speed", color: "#5fa8ae" },
  { key: "wait_efficiency", label: "Little waiting", color: "#e8b7a6" },
  { key: "bandwidth_efficiency", label: "Low bandwidth", color: "#c8664a" },
];
const DEFAULT_REWARD_WEIGHTS: Record<string, number> = { quality: 0.5, learning_speed: 0.2, wait_efficiency: 0.15, bandwidth_efficiency: 0.15 };

/** Every setting the sweep trained, scored the way the master ranks them (reward v2). */
function SweepScorecard({ group, module, before, after }: { group: ExperimentGroup | null; module: ModuleKind; before: Configuration; after: Configuration }) {
  const candidates = group?.kind === "topology_optimization" ? group.candidates ?? [] : [];
  if (candidates.length === 0) return null;
  const keyOf = (candidate: TopologyCandidate) =>
    module === "aggregation" ? candidate.aggregation ?? "" : module === "sync" ? candidate.sync_mode ?? "" : candidate.topology;
  const names = module === "aggregation" ? AGGREGATION_NAMES : module === "sync" ? SYNC_NAMES : TOPOLOGY_NAMES;
  const current = module === "aggregation" ? before.aggregation : module === "sync" ? before.sync_mode : before.topology;
  const chosen = module === "aggregation" ? after.aggregation : module === "sync" ? after.sync_mode : after.topology;
  const weights = group?.reward_config?.weights ?? DEFAULT_REWARD_WEIGHTS;
  const gate = group?.reward_config?.quality_gate_min_worker_accuracy;
  const rows = [...candidates].sort((left, right) => (right.mean_reward ?? 0) - (left.mean_reward ?? 0));
  const top = Math.max(...rows.map((row) => row.mean_reward ?? 0)) || 1;
  const anyPassed = rows.some((row) => row.passes_quality_gate);
  const what = module === "aggregation" ? "aggregation rule" : module === "sync" ? "synchronization mode" : "topology";
  return (
    <div className="decision-sweep">
      <strong>
        How the sweep chose the {what}: {rows.length} settings trained for {group?.rounds ?? "a few"} rounds each, ranked by reward
      </strong>
      <p className="decision-sweep-rule">
        Reward = {REWARD_PARTS.map((part) => `${Math.round((weights[part.key] ?? 0) * 100)}% ${part.label.toLowerCase()}`).join(" + ")}.
        {gate !== undefined && (anyPassed
          ? ` Only settings whose weakest worker reaches ${percent(gate)} can win.`
          : ` No setting brought the weakest worker to ${percent(gate)}, so the highest reward wins.`)}
      </p>
      <div className="decision-sweep-head" aria-hidden="true">
        <span>Setting</span><span>Reward (weighted parts)</span><span>Reward</span><span>Accuracy</span><span>Weakest worker</span>
      </div>
      <ul>
        {rows.map((row) => {
          const key = keyOf(row);
          return (
            <li key={key} className={key === chosen ? "selected" : ""}>
              <span className="decision-sweep-name">
                {names[key] ?? key}
                {key === chosen && <em className="chosen">chosen</em>}
                {key === current && <em className="current">before</em>}
              </span>
              <div className="decision-sweep-bar" style={{ width: `${(100 * (row.mean_reward ?? 0)) / top}%` }} title={REWARD_PARTS.map((part) => `${part.label}: ${(row.mean_components?.[part.key] ?? 0).toFixed(2)}`).join(" · ")}>
                {REWARD_PARTS.map((part) => {
                  const share = (weights[part.key] ?? 0) * (row.mean_components?.[part.key] ?? 0);
                  return <i key={part.key} style={{ flexGrow: share, background: part.color }} />;
                })}
              </div>
              <strong>{(row.mean_reward ?? 0).toFixed(3)}</strong>
              <span className="decision-sweep-num">{percent(row.mean_final_accuracy)}</span>
              <span className="decision-sweep-num">{percent(row.mean_min_worker_accuracy)}</span>
            </li>
          );
        })}
      </ul>
      <div className="decision-hpo-legend">
        {REWARD_PARTS.map((part) => (
          <span key={part.key}><i style={{ background: part.color }} />{part.label}</span>
        ))}
      </div>
    </div>
  );
}

function ArchitectureView({ config, other, reference }: { config: Configuration; other: Configuration; reference?: number | null }) {
  const detail = config.architecture_detail;
  const layers = detail ? layersFromNASArchitecture(detail) : [];
  const otherLayers = other.architecture_detail ? layersFromNASArchitecture(other.architecture_detail) : [];
  const ratio = reference && config.parameter_count ? reference / config.parameter_count : null;
  const input = detail && "input_shape" in detail && Array.isArray(detail.input_shape) ? detail.input_shape : null;
  const dataset = detail && "dataset_name" in detail && typeof detail.dataset_name === "string" ? detail.dataset_name : null;
  const same = otherLayers.length > 0 && layerSignature(layers) === layerSignature(otherLayers);
  return (
    <div className={`decision-module ${config.architecture !== other.architecture ? "changed" : ""}`}>
      <strong className="decision-module-name">{config.architecture}</strong>
      <span className="decision-module-sub">
        {formatCount(config.parameter_count)} parameters{ratio && ratio > 1.001 ? ` · ${ratio.toFixed(2)}× smaller` : ""}
      </span>
      {layers.length > 0 ? (
          <LayeredArchitectureView
            layers={layers}
            title={`${config.architecture} · ${layers.length} layers${same ? " (same layers)" : ""}`}
            inputLabel={`${dataset ? (DATASET_NAMES[dataset] ?? dataset) : "Model"} input`}
            inputShape={input ? input.join(" × ") : "input"}
            note={detail && !("layers" in detail) ? "Layer sequence inferred from the block settings; block sizes are illustrative." : undefined}
          />
      ) : (
        <p className="decision-caption">Layer list not reported by the master for this model.</p>
      )}
      <ParameterBar value={config.parameter_count} reference={Math.max(config.parameter_count ?? 0, other.parameter_count ?? 0)} />
    </div>
  );
}

function HyperparameterView({ config, other }: { config: Configuration; other: Configuration }) {
  const rows: Array<[string, keyof NonNullable<Configuration["hyperparameters"]>]> = [
    ["Optimizer", "optimizer"],
    ["Learning rate", "learning_rate"],
    ["Batch size", "batch_size"],
  ];
  return (
    <div className="decision-module">
      <strong className="decision-module-name">{config.architecture}</strong>
      <div className="decision-hparams">
        {rows.map(([label, key]) => {
          const value = config.hyperparameters?.[key];
          const changed = value !== undefined && other.hyperparameters?.[key] !== undefined && value !== other.hyperparameters?.[key];
          return (
            <div key={key} className={`decision-hparam ${changed ? "changed" : ""}`}>
              <small>{label}</small>
              <strong>{value === undefined ? "default" : key === "learning_rate" ? formatRate(Number(value)) : String(value)}</strong>
              {changed && <span>changed</span>}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function formatRate(value: number): string {
  return Number.isFinite(value) ? (value < 0.01 ? value.toExponential(0).replace("e-", "e−") : String(value)) : "–";
}

type Hyper = NonNullable<Configuration["hyperparameters"]>;
const sameHyper = (left: Hyper | null | undefined, right: Hyper | null | undefined) =>
  Boolean(left && right && left.optimizer === right.optimizer && left.learning_rate === right.learning_rate && left.batch_size === right.batch_size);

/** Every HPO trial: learning rate (log scale) against validation accuracy, one line per optimizer and batch size. */
function HpoChart({ group, before, after }: { group: ExperimentGroup | null; before: Hyper | null; after: Hyper | null }) {
  const trials = (group?.hpo_results ?? [])
    .filter((row) => row.architecture.training)
    .map((row) => ({ ...(row.architecture.training as Hyper), accuracy: row.validation_accuracy }));
  if (trials.length === 0) return null;
  const width = 560;
  const height = 220;
  const pad = { left: 46, right: 18, top: 16, bottom: 40 };
  const logs = trials.map((trial) => Math.log10(trial.learning_rate));
  const [minX, maxX] = [Math.min(...logs), Math.max(...logs)];
  const accuracies = trials.map((trial) => trial.accuracy);
  const low = Math.max(0, Math.floor((Math.min(...accuracies) - 0.02) * 20) / 20);
  const high = Math.min(1, Math.ceil((Math.max(...accuracies) + 0.02) * 20) / 20);
  const x = (rate: number) => pad.left + (maxX === minX ? 0.5 : (Math.log10(rate) - minX) / (maxX - minX)) * (width - pad.left - pad.right);
  const y = (accuracy: number) => pad.top + (1 - (accuracy - low) / (high - low || 1)) * (height - pad.top - pad.bottom);
  const series = new Map<string, typeof trials>();
  for (const trial of trials) {
    const key = `${trial.optimizer} · batch ${trial.batch_size}`;
    series.set(key, [...(series.get(key) ?? []), trial]);
  }
  const colors = ["#0d717b", "#c8664a", "#5fa8ae", "#011a24"];
  const rates = [...new Set(trials.map((trial) => trial.learning_rate))].sort((left, right) => left - right);
  const ticks = [low, (low + high) / 2, high];
  const best = trials.find((trial) => sameHyper(trial, after));
  const startedAt = trials.find((trial) => sameHyper(trial, before));
  return (
    <figure className="decision-hpo">
      <figcaption>
        Hyperparameter trials ({trials.length}): validation accuracy of each setting on the workers
      </figcaption>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`HPO trials: ${trials.map((trial) => `${trial.optimizer} lr ${trial.learning_rate} batch ${trial.batch_size} ${percent(trial.accuracy)}`).join(", ")}`}>
        {ticks.map((tick) => (
          <g key={tick}>
            <line x1={pad.left} x2={width - pad.right} y1={y(tick)} y2={y(tick)} className="grid" />
            <text x={pad.left - 8} y={y(tick) + 4} textAnchor="end">{percent(tick)}</text>
          </g>
        ))}
        {rates.map((rate) => (
          <text key={rate} x={x(rate)} y={height - pad.bottom + 18} textAnchor="middle">{formatRate(rate)}</text>
        ))}
        <text x={(pad.left + width - pad.right) / 2} y={height - 6} textAnchor="middle" className="axis-title">learning rate (log scale)</text>
        {[...series.entries()].map(([key, points], index) => {
          const sorted = [...points].sort((left, right) => left.learning_rate - right.learning_rate);
          const color = colors[index % colors.length];
          return (
            <g key={key}>
              <polyline fill="none" stroke={color} strokeWidth={2} points={sorted.map((point) => `${x(point.learning_rate)},${y(point.accuracy)}`).join(" ")} />
              {sorted.map((point) => (
                <circle key={point.learning_rate} cx={x(point.learning_rate)} cy={y(point.accuracy)} r={4} fill="#ffffff" stroke={color} strokeWidth={2} />
              ))}
            </g>
          );
        })}
        {startedAt && (
          <g className="marker before">
            <circle cx={x(startedAt.learning_rate)} cy={y(startedAt.accuracy)} r={9} />
            <text x={x(startedAt.learning_rate)} y={y(startedAt.accuracy) + 22} textAnchor="middle">before</text>
          </g>
        )}
        {best && (
          <g className="marker after">
            <circle cx={x(best.learning_rate)} cy={y(best.accuracy)} r={7} />
            <text x={x(best.learning_rate)} y={y(best.accuracy) - 13} textAnchor="middle">chosen · {percent(best.accuracy)}</text>
          </g>
        )}
      </svg>
      <div className="decision-hpo-legend">
        {[...series.keys()].map((key, index) => (
          <span key={key}><i style={{ background: colors[index % colors.length] }} />{key}</span>
        ))}
        <span><i className="ring" />setting before this step</span>
        <span><i className="dot" />setting HPO chose</span>
      </div>
    </figure>
  );
}

/** What the search changed between the old and new model, in words. */
function ArchitectureDiff({ before, after }: { before: Configuration; after: Configuration }) {
  if (!before.architecture_detail || !after.architecture_detail) return null;
  const summarize = (layers: NASArchitectureLayer[]) => {
    const convs = layers.filter((layer) => layer.type === "conv2d" || layer.type === "separable_conv2d");
    const dense = layers.filter((layer) => layer.type === "dense");
    return {
      conv: convs.length,
      filters: convs.map((layer) => layer.filters ?? 32).join("·") || "none",
      kernels: [...new Set(convs.map((layer) => `${layer.kernel_size ?? 3}×${layer.kernel_size ?? 3}`))].join(", ") || "–",
      hidden: dense.slice(0, -1).map((layer) => layer.units ?? 0).join("·") || "none",
      dropout: layers.filter((layer) => layer.type === "dropout").map((layer) => `${Math.round((layer.rate ?? 0) * 100)}%`).join(", ") || "none",
      layers: layers.length,
    };
  };
  const old = summarize(layersFromNASArchitecture(before.architecture_detail));
  const next = summarize(layersFromNASArchitecture(after.architecture_detail));
  const rows: Array<[string, string, string]> = [
    ["Layers", String(old.layers), String(next.layers)],
    ["Conv layers", String(old.conv), String(next.conv)],
    ["Conv filters", old.filters, next.filters],
    ["Kernel", old.kernels, next.kernels],
    ["Hidden dense", old.hidden, next.hidden],
    ["Dropout", old.dropout, next.dropout],
    ["Parameters", formatCount(before.parameter_count), formatCount(after.parameter_count)],
  ];
  const changes = rows.filter(([, left, right]) => left !== right);
  return (
    <div className="decision-diff" aria-label="What changed in the model">
      <strong>{changes.length === 0 ? "Same model: the search kept every layer." : "What changed in the model"}</strong>
      {changes.length > 0 && (
        <ul>
          {changes.map(([label, left, right]) => (
            <li key={label}><small>{label}</small><span className="old">{left}</span>→<span className="new">{right}</span></li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** NAS picks the final design in a short federated round among its best candidates and the seed models. */
function NasSelection({ group }: { group: ExperimentGroup | null }) {
  const stage = group?.federated_stage ?? [];
  if (stage.length === 0) return null;
  const chosen = group?.selected_architecture?.id;
  const rows = [...stage].sort((left, right) => (right.federated_global_validation_accuracy ?? 0) - (left.federated_global_validation_accuracy ?? 0));
  const winner = rows.find((row) => row.architecture_id === chosen);
  const bestSearched = rows.find((row) => !row.nas_seed);
  const top = Math.max(...rows.map((row) => row.federated_global_validation_accuracy ?? 0)) || 1;
  return (
    <div className="decision-nas-stage">
      <strong>How NAS chose: a {rows[0]?.rounds ?? 5}-round federated test of the best designs and the current model</strong>
      {winner?.nas_seed && bestSearched && (
        <p className="decision-nas-note">
          NAS kept the current model: in the federated test it reached {percent(winner.federated_global_validation_accuracy)},
          above the best searched design ({bestSearched.architecture_id}, {percent(bestSearched.federated_global_validation_accuracy)}),
          so no new architecture was installed.
        </p>
      )}
      <ul>
        {rows.map((row) => (
          <li key={row.architecture_id} className={row.architecture_id === chosen ? "selected" : ""}>
            <span>
              {row.nas_seed ? "current model (seed)" : row.architecture_id} · {formatCount(row.parameter_count)}
              {row.architecture_id === chosen ? " ✓ selected" : ""}
            </span>
            <div className="decision-accuracy-track"><span className={row.architecture_id === chosen ? "after" : "before"} style={{ width: `${(100 * (row.federated_global_validation_accuracy ?? 0)) / top}%` }} /></div>
            <strong>{percent(row.federated_global_validation_accuracy)}</strong>
          </li>
        ))}
      </ul>
    </div>
  );
}

function TrainingView({ config }: { config: Configuration }) {
  return (
    <dl className="decision-config">
      <dt>Topology</dt><dd>{TOPOLOGY_NAMES[config.topology] ?? config.topology}</dd>
      <dt>Aggregation</dt><dd>{AGGREGATION_NAMES[config.aggregation] ?? config.aggregation}</dd>
      <dt>Sync</dt><dd>{SYNC_NAMES[config.sync_mode] ?? config.sync_mode}</dd>
      <dt>Model</dt><dd>{config.architecture} · {formatCount(config.parameter_count)}</dd>
    </dl>
  );
}

function ParameterBar({ value, reference }: { value: number | null; reference: number | null }) {
  if (!value || !reference) return null;
  return (
    <div className="decision-param-bar" title={`${formatCount(value)} of ${formatCount(reference)} parameters`}>
      <span style={{ width: `${Math.min(100, (100 * value) / reference)}%` }} />
    </div>
  );
}

/* ------------------------------------------------------------------ measurement */

function AccuracyCompare({ action }: { action: AgentAction }) {
  const before = action.beforeAccuracy;
  const after = action.afterAccuracy;
  if (before === null && after === null) return null;
  const delta = before !== null && after !== null ? (after - before) * 100 : null;
  const label = action.measurement ? "Equal-budget measurement" : "Validation accuracy of this training";
  return (
    <div className="decision-accuracy">
      <span className="decision-accuracy-title">{label}</span>
      <AccuracyRow name="Best before" value={before} kind="before" />
      <AccuracyRow name={action.measurement ? "With the change" : "This step"} value={after} kind={action.outcome === "reverted" || action.outcome === "not_kept" ? "worse" : "after"} />
      {delta !== null && (
        <span className={`decision-delta ${delta >= 0 ? "up" : "down"}`}>
          {delta >= 0 ? "+" : "−"}{Math.abs(delta).toFixed(1)} points
        </span>
      )}
    </div>
  );
}

function AccuracyRow({ name, value, kind }: { name: string; value: number | null; kind: string }) {
  return (
    <div className="decision-accuracy-row">
      <span>{name}</span>
      <div className="decision-accuracy-track">
        {value !== null && <span className={kind} style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} />}
      </div>
      <strong>{percent(value)}</strong>
    </div>
  );
}

function Candidates({ group, step }: { group: ExperimentGroup | null; step: string }) {
  if (!group) return null;
  const items: Array<{ label: string; value: number | null; selected: boolean }> = [];
  if (group.kind === "topology_optimization" && group.candidates?.length) {
    const dimension = (group as ExperimentGroup & { dimension?: string }).dimension ?? "topology";
    const chosen = group.selected_configuration as (Record<string, string> | undefined);
    for (const candidate of group.candidates) {
      const raw = candidate as unknown as Record<string, string>;
      const key = dimension === "aggregation" ? raw.aggregation : dimension === "sync" ? raw.sync_mode : candidate.topology;
      const names = dimension === "aggregation" ? AGGREGATION_NAMES : dimension === "sync" ? SYNC_NAMES : TOPOLOGY_NAMES;
      const chosenKey = dimension === "aggregation" ? chosen?.aggregation : dimension === "sync" ? chosen?.sync_mode : chosen?.topology;
      items.push({ label: names[key] ?? key, value: candidate.mean_final_accuracy ?? null, selected: key === chosenKey });
    }
  } else if (group.kind === "hyperparameter_search" && group.hpo_results?.length) {
    const chosen = group.selected_hyperparameters;
    for (const row of group.hpo_results) {
      const training = row.architecture.training;
      items.push({
        label: training ? `${training.optimizer} · lr ${training.learning_rate} · bs ${training.batch_size}` : row.architecture.id,
        value: row.validation_accuracy,
        selected: Boolean(training && chosen && training.optimizer === chosen.optimizer && training.learning_rate === chosen.learning_rate && training.batch_size === chosen.batch_size),
      });
    }
  } else if (group.kind === "dataset_architecture_search" && group.nas_candidates?.length) {
    const chosen = group.selected_architecture?.id;
    [...group.nas_candidates]
      .sort((left, right) => right.mean_validation_accuracy - left.mean_validation_accuracy)
      .slice(0, 6)
      .forEach((candidate) => items.push({ label: `${candidate.architecture.id} · ${formatCount(candidate.parameter_count)}`, value: candidate.mean_validation_accuracy, selected: candidate.architecture.id === chosen }));
  }
  if (items.length === 0) return null;
  const top = Math.max(...items.map((item) => item.value ?? 0)) || 1;
  return (
    <details className="decision-candidates">
      <summary>What the {step === "run_nas" ? "search" : "sweep"} compared ({items.length} candidates)</summary>
      <ul>
        {items.map((item, index) => (
          <li key={`${item.label}-${index}`} className={item.selected ? "selected" : ""}>
            <span>{item.label}{item.selected ? " ✓ selected" : ""}</span>
            <div className="decision-accuracy-track"><span className={item.selected ? "after" : "before"} style={{ width: `${(100 * (item.value ?? 0)) / top}%` }} /></div>
            <strong>{percent(item.value)}</strong>
          </li>
        ))}
      </ul>
    </details>
  );
}

function CommandList({ title, commands, collapsed = false }: { title: string; commands: SupervisorCommand[]; collapsed?: boolean }) {
  if (commands.length === 0) return null;
  const body = (
    <ol className="decision-command-list">
      {commands.map((command) => (
        <li key={command.id} className={command.status === "executed" ? "" : "failed"}>
          <div className="decision-command-meta">
            <code className="decision-command-name">{command.action}</code>
            <time dateTime={command.sent_at}>{formatTime(command.sent_at)}</time>
            {command.status !== "executed" && <span className="decision-command-status">{command.status}</span>}
            {command.group_id && <span className="decision-command-group" title="Experiment this command started">→ {command.group_id}</span>}
          </div>
          <pre className="decision-command-payload">{commandJson(command, true)}</pre>
          {commandJson(command, true) !== commandJson(command, false) && (
            <details className="decision-command-full">
              <summary>Full payload</summary>
              <pre className="decision-command-payload">{commandJson(command, false)}</pre>
            </details>
          )}
          {command.message && <p className="decision-command-message">{command.message}</p>}
        </li>
      ))}
    </ol>
  );
  return (
    <details className="decision-commands" open={!collapsed}>
      <summary>
        {title} <span>({commands.length})</span>
      </summary>
      {body}
    </details>
  );
}

function formatTime(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function percent(value: number | null | undefined): string {
  return typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "–";
}

function formatCount(value: number | null | undefined): string {
  if (typeof value !== "number") return "–";
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(2)}M`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(1)}k`;
  return String(value);
}
