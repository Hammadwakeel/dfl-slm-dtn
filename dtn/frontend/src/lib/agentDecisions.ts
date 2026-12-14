import type {
  ExperimentGroup,
  NASArchitecture,
  SupervisorEvent,
  SupervisorExperiment,
  SupervisorCommand,
  SupervisorRun,
} from "../api/client";

/** What part of the DFL system an agent step changes. */
export type ModuleKind =
  | "topology"
  | "learned_topology"
  | "architecture"
  | "hyperparameters"
  | "aggregation"
  | "sync"
  | "pruning"
  | "training"
  /** A whole configuration (model, topology, lr, batch, ...) chosen in one decision. */
  | "configuration";

export interface Hyperparameters {
  optimizer: string;
  learning_rate: number;
  batch_size: number;
}

/** The DFL configuration in force before or after one agent step. */
export interface Configuration {
  topology: string;
  aggregation: string;
  sync_mode: string;
  architecture: string;
  parameter_count: number | null;
  architecture_detail: NASArchitecture | null;
  hyperparameters: Hyperparameters | null;
  senders: Record<string, string[]> | null;
}

export type ActionOutcome = "kept" | "reverted" | "not_kept" | "applied" | "failed" | "pending";

export interface AgentAction {
  index: number;
  step: string;
  module: ModuleKind;
  source: string | null;
  /** The SLM that answered (base or fine-tuned), when the master reported it. */
  model: string | null;
  rationale: string | null;
  decidedAt: string | null;
  before: Configuration;
  after: Configuration;
  /** Best validation accuracy before the step (what the measurement must beat). */
  beforeAccuracy: number | null;
  /** Validation accuracy of the step's own equal-budget training. */
  afterAccuracy: number | null;
  outcome: ActionOutcome;
  experiment: SupervisorExperiment;
  measurement: SupervisorExperiment | null;
  group: ExperimentGroup | null;
  /** The commands the agent sent to carry out the step, in order. */
  commands: SupervisorCommand[];
  /** The commands that started the step's equal-budget measurement. */
  measurementCommands: SupervisorCommand[];
}

export const STEP_MODULES: Record<string, ModuleKind> = {
  optimize_topology: "topology",
  learn_topology: "learned_topology",
  run_nas: "architecture",
  run_hpo: "hyperparameters",
  optimize_aggregation: "aggregation",
  optimize_sync: "sync",
  prune_model: "pruning",
  train_final: "training",
  continue_training: "training",
};

/** Steps whose change is measured afterwards by a separate equal-budget training. */
const MEASURED = new Set(["run_nas", "run_hpo", "optimize_topology", "optimize_aggregation", "optimize_sync"]);
const SKIPPED = new Set(["prepare_data", "initial_model", "measure_step", "ablation_training"]);

function accuracyOf(experiment: SupervisorExperiment | null | undefined): number | null {
  const value = experiment?.validation_accuracy;
  return typeof value === "number" ? value : null;
}

function architectureOf(group: ExperimentGroup | undefined, key: "architecture" | "selected_architecture"): NASArchitecture | null {
  const value = group?.[key];
  return value && typeof value === "object" && "id" in value ? (value as NASArchitecture) : null;
}

function trainingOf(architecture: NASArchitecture | null): Hyperparameters | null {
  if (architecture && "training" in architecture && architecture.training) {
    const { optimizer, learning_rate, batch_size } = architecture.training;
    return { optimizer, learning_rate, batch_size };
  }
  return null;
}

/**
 * Replay a supervisor run into one card per agent action: the configuration before
 * the step, the configuration it proposed, and whether its measurement kept it.
 */
export function deriveAgentActions(
  run: SupervisorRun,
  groups: ExperimentGroup[] = [],
  commands: SupervisorCommand[] = [],
): AgentAction[] {
  const byGroup = new Map(groups.map((group) => [group.group_id, group]));
  const experiments = run.state?.experiments ?? [];
  const decisions = [...(run.events ?? [])]
    .filter((event) => event.event_type === "decision")
    .sort((left, right) => left.id - right.id);
  const used = new Set<number>();
  const takeDecision = (step: string): SupervisorEvent | null => {
    const found = decisions.find((event) => !used.has(event.id) && event.details?.step === step) ?? null;
    if (found) used.add(found.id);
    return found;
  };

  let current: Configuration = {
    topology: run.goal.topology,
    aggregation: run.goal.aggregation,
    sync_mode: run.goal.sync_mode,
    architecture: "baseline",
    parameter_count: null,
    architecture_detail: null,
    hyperparameters: null,
    senders: null,
  };
  let best: number | null = null;
  const actions: AgentAction[] = [];

  experiments.forEach((experiment, index) => {
    const group = byGroup.get(experiment.group_id) ?? null;
    if (experiment.step === "baseline_training") {
      if (experiment.status === "completed") {
        // The master labels the baseline group with a placeholder design; the supervisor
        // keeps the model it actually installed on the workers.
        const installed = run.state?.baseline_architecture;
        const detail =
          installed && "layers" in installed && Array.isArray(installed.layers) && installed.layers.length > 0
            ? installed
            : architectureOf(group ?? undefined, "architecture");
        current = {
          ...current,
          topology: experiment.topology ?? current.topology,
          architecture: experiment.architecture ?? current.architecture,
          parameter_count: experiment.parameter_count ?? current.parameter_count,
          architecture_detail: detail ?? current.architecture_detail,
          hyperparameters: trainingOf(detail) ?? current.hyperparameters,
        };
        best = accuracyOf(experiment);
      }
      return;
    }
    // Whole-configuration policies (SLM Agent, random configuration, ...) record each trial as
    // ablation_training; only a fixed ablation list (goal.ablation_configs) is not an agent action.
    const wholeConfiguration = experiment.step === "ablation_training" && !run.goal.ablation_configs?.length;
    if (SKIPPED.has(experiment.step) && !wholeConfiguration) return;
    const module: ModuleKind | undefined = wholeConfiguration ? "configuration" : STEP_MODULES[experiment.step];
    if (!module) return;

    const decision = takeDecision(experiment.step);
    const before = { ...current };
    const after = { ...current };
    if (module === "topology") after.topology = experiment.selected_topology ?? experiment.topology ?? before.topology;
    if (module === "aggregation") after.aggregation = experiment.selected_aggregation ?? before.aggregation;
    if (module === "sync") after.sync_mode = experiment.selected_sync_mode ?? before.sync_mode;
    if (module === "learned_topology") {
      after.topology = "learned";
      after.senders = experiment.topology_learning?.senders ?? null;
    }
    if (module === "architecture" || module === "hyperparameters" || module === "pruning" || module === "training") {
      after.architecture = experiment.architecture ?? before.architecture;
      after.parameter_count = experiment.parameter_count ?? before.parameter_count;
    }
    if (module === "architecture" || module === "hyperparameters") {
      const detail = architectureOf(group ?? undefined, "selected_architecture");
      // Reuse the old layer list only for the same model (HPO); a new model whose search
      // group has not loaded yet must not be drawn with the old model's layers.
      after.architecture_detail = detail ?? (after.architecture === before.architecture ? before.architecture_detail : null);
      after.hyperparameters = experiment.hyperparameters ?? trainingOf(detail) ?? before.hyperparameters;
    }
    if (module === "training") {
      // The master records the requested model; trust it only when it names the trained one.
      const recorded = architectureOf(group ?? undefined, "architecture");
      after.architecture_detail = recorded && recorded.id === experiment.architecture ? recorded : before.architecture_detail;
    }
    if (module === "configuration") {
      const trial = experiment as SupervisorExperiment & { aggregation?: string | null; sync_mode?: string | null };
      const recorded = architectureOf(group ?? undefined, "architecture");
      after.topology = experiment.topology ?? before.topology;
      after.aggregation = trial.aggregation ?? before.aggregation;
      after.sync_mode = trial.sync_mode ?? before.sync_mode;
      after.architecture = experiment.architecture ?? before.architecture;
      after.parameter_count = experiment.parameter_count ?? before.parameter_count;
      after.architecture_detail = recorded && recorded.id === experiment.architecture ? recorded : null;
      after.hyperparameters = experiment.hyperparameters ?? trainingOf(recorded) ?? before.hyperparameters;
      after.senders = null;
    }
    if (module === "pruning") {
      const ratio = experiment.pruning?.ratio;
      after.architecture_detail = ratio ? prunedArchitecture(before.architecture_detail, ratio, after.architecture) : null;
    }

    let outcome: ActionOutcome;
    let measurement: SupervisorExperiment | null = null;
    let afterAccuracy: number | null = null;
    const beforeAccuracy = best;
    if (experiment.status !== "completed") {
      outcome = "failed";
    } else if (MEASURED.has(experiment.step)) {
      for (const later of experiments.slice(index + 1)) {
        if (later.step === "measure_step" && later.measures === experiment.step) {
          measurement = later;
          break;
        }
        if (!SKIPPED.has(later.step)) break;
      }
      if (measurement) {
        afterAccuracy = accuracyOf(measurement);
        // The measurement trained the model the workers actually had installed.
        const trained = architectureOf(byGroup.get(measurement.group_id), "architecture");
        if (trained && trained.id === after.architecture && (module === "architecture" || module === "hyperparameters")) {
          after.architecture_detail = trained;
          after.hyperparameters = experiment.hyperparameters ?? trainingOf(trained) ?? after.hyperparameters;
        }
        outcome = measurement.accepted === false ? "reverted" : "kept";
      } else {
        outcome = run.goal.measure_each_step && run.status === "running" ? "pending" : "applied";
      }
    } else {
      afterAccuracy = accuracyOf(experiment);
      if (module === "pruning") outcome = experiment.pruning?.accepted === false ? "reverted" : "kept";
      else if (module === "learned_topology" || module === "configuration") outcome = afterAccuracy !== null && (best === null || afterAccuracy > best) ? "kept" : "not_kept";
      else outcome = "applied";
    }

    // The learned graph is a probe: the selected topology stays unless the backend adopts it.
    if (outcome === "kept" || outcome === "applied") {
      if (module !== "learned_topology") current = after;
    }
    if (afterAccuracy !== null && outcome !== "reverted" && (best === null || afterAccuracy > best)) best = afterAccuracy;

    actions.push({
      index: actions.length + 1,
      step: experiment.step,
      module,
      source: typeof decision?.details?.source === "string" ? decision.details.source : null,
      model: typeof decision?.details?.model === "string" ? decision.details.model : null,
      rationale: decision ? rationaleOf(decision.message) : null,
      decidedAt: decision?.created_at ?? null,
      before,
      after,
      beforeAccuracy,
      afterAccuracy,
      outcome,
      experiment,
      measurement,
      group,
      commands: commandsFor(commands, experiment),
      measurementCommands: measurement ? commandsFor(commands, measurement) : [],
    });
  });
  return actions;
}

/**
 * The commands that carried out one experiment: the command that started it (the one
 * that returned its group id) and the set-up commands of the same step sent just before.
 */
export function commandsFor(commands: SupervisorCommand[], experiment: SupervisorExperiment): SupervisorCommand[] {
  const last = commands.findIndex((command) => command.group_id === experiment.group_id);
  if (last < 0) return [];
  const step = commands[last].step;
  let first = last;
  while (first > 0 && commands[first - 1].step === step && step !== null && !commands[first - 1].group_id) first -= 1;
  return commands.slice(first, last + 1);
}

/** The command as the agent sent it; with ``short``, long layer lists and arrays are summarized. */
export function commandJson(command: SupervisorCommand, short: boolean): string {
  const shorten = (value: unknown): unknown => {
    if (!short) return value;
    if (Array.isArray(value)) return value.length > 8 ? [...value.slice(0, 8).map(shorten), `… ${value.length - 8} more`] : value.map(shorten);
    if (value && typeof value === "object") {
      const record = value as Record<string, unknown>;
      if (Array.isArray(record.layers)) {
        const name = typeof record.id === "string" && record.id ? `architecture ${record.id}` : "architecture";
        return `‹${name} · ${record.layers.length} layers›`;
      }
      return Object.fromEntries(Object.entries(record).map(([key, item]) => [key, shorten(item)]));
    }
    return value;
  };
  return JSON.stringify({ action: command.action, parameters: shorten(command.parameters) }, null, 2);
}

/**
 * The layer list after structured pruning, as common/pruning.py computes it: every
 * conv / dense layer except the classifier keeps round(units * (1 - ratio)), at least 4.
 */
export function prunedArchitecture(architecture: NASArchitecture | null, ratio: number, id: string): NASArchitecture | null {
  if (!architecture || !("layers" in architecture) || !Array.isArray(architecture.layers)) return null;
  const layers = architecture.layers;
  const classifier = layers.map((layer) => layer.type).lastIndexOf("dense");
  return {
    ...architecture,
    id,
    layers: layers.map((layer, index) => {
      const key = layer.type === "dense" ? "units" : layer.type === "conv2d" || layer.type === "separable_conv2d" ? "filters" : null;
      const units = key ? layer[key] : undefined;
      if (!key || index === classifier || typeof units !== "number") return layer;
      return { ...layer, [key]: Math.max(Math.min(4, units), Math.round(units * (1 - ratio))) };
    }),
  };
}

/** "optimize_topology chosen by slm: <reason>" → "<reason>". */
export function rationaleOf(message: string): string {
  const match = /^[a-z_]+ chosen by [a-z_]+:\s*/i.exec(message);
  return match ? message.slice(match[0].length) : message;
}

export interface Edge {
  from: string;
  to: string;
  directed: boolean;
}

/** Peer links of a topology over the given (sorted) workers. */
export function topologyEdges(topology: string, nodes: string[], senders?: Record<string, string[]> | null): Edge[] {
  const n = nodes.length;
  if (topology === "learned") {
    return Object.entries(senders ?? {}).flatMap(([receiver, from]) =>
      from.map((sender) => ({ from: sender, to: receiver, directed: true })),
    );
  }
  const edges: Edge[] = [];
  nodes.forEach((node, index) => {
    const next = nodes[(index + 1) % n];
    if (topology === "mesh") nodes.slice(index + 1).forEach((peer) => edges.push({ from: node, to: peer, directed: false }));
    else if (topology === "bidirectional_ring" && n > 1) edges.push({ from: node, to: next, directed: false });
    else if (topology === "chain" && index + 1 < n) edges.push({ from: node, to: next, directed: false });
    else if (topology === "star" && index > 0) edges.push({ from: nodes[0], to: node, directed: false });
    else if ((topology === "directed_ring" || topology === "ring") && n > 1) edges.push({ from: node, to: next, directed: true });
  });
  return edges;
}

/** Directed message pairs ("a>b") an edge list carries; an undirected link carries both. */
export function edgePairs(edges: Edge[]): Set<string> {
  const pairs = new Set<string>();
  for (const edge of edges) {
    pairs.add(`${edge.from}>${edge.to}`);
    if (!edge.directed) pairs.add(`${edge.to}>${edge.from}`);
  }
  return pairs;
}

export interface GraphStats {
  /** Drawn links (an undirected link counts once). */
  links: number;
  /** Models sent per round: an undirected link carries one each way. */
  messages: number;
  /** Mean number of peers each worker receives from. */
  inDegree: number;
  /** Longest shortest path (hops) a model needs to reach every worker; null if some worker is unreachable. */
  hops: number | null;
}

/** How connected a topology is: links, messages per round, in-degree and diameter. */
export function graphStats(edges: Edge[], nodes: string[]): GraphStats {
  const pairs = edgePairs(edges);
  const out = new Map(nodes.map((node) => [node, [] as string[]]));
  for (const pair of pairs) {
    const [from, to] = pair.split(">");
    out.get(from)?.push(to);
  }
  let hops = 0;
  for (const start of nodes) {
    const distance = new Map([[start, 0]]);
    const queue = [start];
    while (queue.length) {
      const node = queue.shift() as string;
      for (const next of out.get(node) ?? []) {
        if (!distance.has(next)) {
          distance.set(next, (distance.get(node) ?? 0) + 1);
          queue.push(next);
        }
      }
    }
    if (distance.size < nodes.length) return { links: edges.length, messages: pairs.size, inDegree: pairs.size / (nodes.length || 1), hops: null };
    hops = Math.max(hops, ...distance.values());
  }
  return { links: edges.length, messages: pairs.size, inDegree: pairs.size / (nodes.length || 1), hops };
}

/** True when the other graph links the same two workers (in either direction). */
export function edgeIn(edge: Edge, pairs: Set<string>): boolean {
  return pairs.has(`${edge.from}>${edge.to}`) || pairs.has(`${edge.to}>${edge.from}`);
}

/** Worker names to draw: the learned graph's real names when known, else W1…Wn. */
export function workerNodes(actions: AgentAction[], experiments: SupervisorExperiment[]): string[] {
  const names = new Set<string>();
  for (const action of actions) {
    for (const [receiver, senders] of Object.entries(action.after.senders ?? {})) {
      names.add(receiver);
      senders.forEach((sender) => names.add(sender));
    }
  }
  if (names.size > 0) return [...names].sort();
  const count = Math.max(0, ...experiments.map((experiment) => experiment.worker_count ?? 0)) || 7;
  return Array.from({ length: count }, (_, index) => `W${index + 1}`);
}

/** Short node label: trailing number of the name ("dfl-worker-03" → "3"). */
export function nodeLabel(name: string, index: number): string {
  const match = /(\d+)$/.exec(name);
  return match ? String(Number(match[1])) : String(index + 1);
}
