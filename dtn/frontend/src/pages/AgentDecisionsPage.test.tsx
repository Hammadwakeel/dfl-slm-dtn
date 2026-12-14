import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import AgentDecisionsPage from "./AgentDecisionsPage";
import type { ExperimentGroup, SupervisorCommand, SupervisorExperiment, SupervisorRun } from "../api/client";
import { commandJson, deriveAgentActions, edgeIn, edgePairs, graphStats, prunedArchitecture, topologyEdges } from "../lib/agentDecisions";

const apiUrl = "http://localhost:8000";

function experiment(step: string, extra: Partial<SupervisorExperiment> = {}): SupervisorExperiment {
  return { step, group_id: `${step}-${Math.random().toString(36).slice(2, 7)}`, kind: "decentralized", status: "completed", ...extra };
}

/** A fair CIFAR-10 run shaped like the recorded 2026-11-25 evidence. */
function runFixture(): SupervisorRun {
  const decision = (id: number, step: string, source = "slm") => ({
    id,
    event_type: "decision",
    message: `${step} chosen by ${source}: reason for ${step}`,
    details: { step, arguments: {}, source, ...(step === "optimize_topology" ? { model: "qwen3.5-dfl:4b" } : {}) },
    created_at: "2026-11-25T10:00:00+00:00",
  });
  return {
    id: "run-1",
    task: "cifar10",
    status: "completed",
    stage: "finished",
    progress: 100,
    current_step: null,
    rationale: null,
    goal: {
      dataset: "cifar10",
      target_accuracy: 0.99,
      max_experiments: 16,
      time_budget_minutes: 720,
      dataset_split: "dirichlet_a01",
      rounds: 10,
      local_epochs: 5,
      topology: "directed_ring",
      nas_budget_seconds: 600,
      aggregation: "fedavg",
      sync_mode: "sync",
      sync_deadline_seconds: 300,
      seed: 42,
      measure_each_step: true,
    },
    state: {
      completed_steps: [],
      experiments: [
        experiment("baseline_training", { group_id: "base", topology: "directed_ring", architecture: "baseline", parameter_count: 324394, validation_accuracy: 0.4246, worker_count: 7 }),
        experiment("optimize_topology", { group_id: "sweep", kind: "topology_optimization", selected_topology: "mesh", topology: "mesh" }),
        experiment("measure_step", { measures: "optimize_topology", topology: "mesh", validation_accuracy: 0.6096, accepted: true }),
        experiment("optimize_sync", { kind: "topology_optimization", selected_sync_mode: "async" }),
        experiment("measure_step", { measures: "optimize_sync", topology: "mesh", validation_accuracy: 0.5946, accepted: false }),
        experiment("prune_model", { architecture: "baseline-pruned30", parameter_count: 161094, validation_accuracy: 0.6578, pruning: { ratio: 0.3, parameters_before: 324394, parameters_after: 161094, compression: 2, accepted: true } }),
      ],
      best: { validation_accuracy: 0.6578, macro_f1: null, group_id: "x", step: "prune_model", architecture: null, topology: "mesh" },
      selected_topology: "mesh",
      nas_architecture: null,
      active: null,
      pending_step: null,
      counters: { slm_decisions: 3, slm_repairs: 0, fallback_decisions: 0, rule_decisions: 0 },
    },
    result: null,
    error: null,
    created_at: "2026-11-25T09:00:00+00:00",
    updated_at: "2026-11-25T15:00:00+00:00",
    completed_at: "2026-11-25T15:00:00+00:00",
    events: [decision(3, "optimize_sync"), decision(2, "optimize_topology"), decision(4, "prune_model")],
  };
}

const sweepGroup = {
  group_id: "sweep",
  kind: "topology_optimization",
  topology: "candidate_sweep",
  status: "completed",
  error: null,
  runs: [],
  selected_configuration: { topology: "mesh", alpha: 0.1, dataset_split: "dirichlet_a01" },
  candidates: [
    { topology: "mesh", alpha: 0.1, mean_final_accuracy: 0.61, mean_reward: 0.5, mean_min_worker_accuracy: 0.55, mean_components: { quality: 0.6, learning_speed: 0.5, wait_efficiency: 0.6, bandwidth_efficiency: 0.05 } },
    { topology: "directed_ring", alpha: 0.1, mean_final_accuracy: 0.42, mean_reward: 0.4, mean_min_worker_accuracy: 0.3, mean_components: { quality: 0.4, learning_speed: 0.3, wait_efficiency: 0.9, bandwidth_efficiency: 0.4 } },
  ],
  reward_config: { version: 2, quality_gate_min_worker_accuracy: 0.9, weights: { quality: 0.5, learning_speed: 0.2, wait_efficiency: 0.15, bandwidth_efficiency: 0.15 } },
} as unknown as ExperimentGroup;

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("deriveAgentActions", () => {
  it("pairs every search step with its measurement and the configuration before it", () => {
    const actions = deriveAgentActions(runFixture(), [sweepGroup]);
    expect(actions.map((action) => [action.step, action.outcome])).toEqual([
      ["optimize_topology", "kept"],
      ["optimize_sync", "reverted"],
      ["prune_model", "kept"],
    ]);
    const [topology, sync, prune] = actions;
    expect(topology.before.topology).toBe("directed_ring");
    expect(topology.after.topology).toBe("mesh");
    expect(topology.beforeAccuracy).toBeCloseTo(0.4246);
    expect(topology.afterAccuracy).toBeCloseTo(0.6096);
    expect(topology.rationale).toBe("reason for optimize_topology");
    expect(topology.group?.group_id).toBe("sweep");
    // The reverted sync change is not carried into the next step's "before".
    expect(sync.before.sync_mode).toBe("sync");
    expect(sync.after.sync_mode).toBe("async");
    expect(prune.before.sync_mode).toBe("sync");
    expect(prune.before.topology).toBe("mesh");
    expect(prune.before.parameter_count).toBe(324394);
    expect(prune.after.parameter_count).toBe(161094);
    expect(prune.beforeAccuracy).toBeCloseTo(0.6096);
  });
});

function command(id: number, step: string | null, action: string, parameters: Record<string, unknown>, group_id: string | null = null): SupervisorCommand {
  return { id, step, reason: step ? `Supervisor step ${step}` : "Keep the run's best model", action, parameters, status: "executed", sent_at: "2026-11-25T10:05:00+00:00", group_id, message: null };
}

/** Commands for runFixture(), with its topology measurement's group id set to "measure-topology". */
function commandsFixture(): SupervisorCommand[] {
  return [
    command(1, "baseline_training", "set_topology", { topology: "directed_ring" }),
    command(2, "baseline_training", "start_training", { rounds: 10, epochs: 5 }, "base"),
    command(3, null, "create_initial_model", { best_checkpoint: "save" }),
    command(4, "optimize_topology", "optimize_topology", { rounds: 4, dimension: "topology", topology: "directed_ring" }, "sweep"),
    command(5, "measure_step", "set_topology", { topology: "mesh" }),
    command(6, "measure_step", "start_training", { rounds: 10, epochs: 5, aggregation: "fedavg" }, "measure-topology"),
  ];
}

describe("baseline architecture", () => {
  it("uses the model the supervisor installed, not the master's placeholder", () => {
    const run = runFixture();
    const installed = { model_type: "custom", layers: [{ type: "conv2d", filters: 32 }, { type: "dense", units: 10 }], input_shape: [32, 32, 3] };
    run.state.baseline_architecture = installed as never;
    const placeholder = { group_id: "base", kind: "decentralized", status: "completed", architecture: { id: "baseline", blocks: 1, channels: 8, kernel_size: 3 } } as unknown as ExperimentGroup;
    const [topology] = deriveAgentActions(run, [placeholder, sweepGroup]);
    expect(topology.before.architecture_detail).toEqual(installed);
  });

  it("does not draw a new NAS model with the old model's layers before its group loads", () => {
    const run = runFixture();
    const installed = { model_type: "custom", layers: [{ type: "conv2d", filters: 32 }, { type: "dense", units: 10 }], input_shape: [32, 32, 3] };
    run.state.baseline_architecture = installed as never;
    run.state.experiments.splice(
      1,
      0,
      experiment("run_nas", { group_id: "nas-pending", kind: "dataset_architecture_search", architecture: "nas-d2-w64x64-k5-conv-h64-drop35", parameter_count: 112800 }),
      experiment("measure_step", { measures: "run_nas", validation_accuracy: 0.5, accepted: true }),
    );
    const nas = deriveAgentActions(run, [sweepGroup]).find((action) => action.step === "run_nas")!;
    expect(nas.before.architecture_detail).toEqual(installed);
    expect(nas.after.architecture).toBe("nas-d2-w64x64-k5-conv-h64-drop35");
    expect(nas.after.architecture_detail).toBeNull();
  });
});

describe("whole-configuration trials", () => {
  function directRun(ablation: boolean): SupervisorRun {
    const run = runFixture();
    run.goal = { ...run.goal, decision_policy: "slm_direct", ...(ablation ? { ablation_configs: [{}] } : {}) };
    run.state.experiments = [
      experiment("baseline_training", { group_id: "base", topology: "directed_ring", architecture: "baseline", parameter_count: 28810, validation_accuracy: 0.7536 }),
      experiment("ablation_training", { group_id: "t1", topology: "mesh", architecture: "large-cnn3-lr1x-bs64", parameter_count: 129770, validation_accuracy: 0.9028,
        hyperparameters: { optimizer: "adam", learning_rate: 0.001, batch_size: 64 } }),
      experiment("ablation_training", { group_id: "t2", topology: "mesh", architecture: "large-cnn3-lr3x-bs64", parameter_count: 129770, validation_accuracy: 0.8973,
        hyperparameters: { optimizer: "adam", learning_rate: 0.003, batch_size: 64 } }),
    ];
    run.events = [1, 2].map((id) => ({ id, event_type: "decision", message: `ablation_training chosen by policy_slm_direct: SLM Agent: trial ${id}`,
      details: { step: "ablation_training", arguments: {}, source: "policy_slm_direct" }, created_at: "2026-12-10T04:00:00+00:00" }));
    return run;
  }

  it("shows each SLM Agent trial as an action, kept only when it beats the best so far", () => {
    const [first, second] = deriveAgentActions(directRun(false));
    expect(first.module).toBe("configuration");
    expect(first.source).toBe("policy_slm_direct");
    expect(first.before.topology).toBe("directed_ring");
    expect(first.after).toMatchObject({ topology: "mesh", architecture: "large-cnn3-lr1x-bs64", parameter_count: 129770 });
    expect(first.outcome).toBe("kept");
    expect(second.before.architecture).toBe("large-cnn3-lr1x-bs64");
    expect(second.after.hyperparameters?.learning_rate).toBe(0.003);
    expect(second.outcome).toBe("not_kept");
  });

  it("keeps fixed ablation retrains out of the agent's actions", () => {
    expect(deriveAgentActions(directRun(true))).toHaveLength(0);
  });
});

describe("graphStats", () => {
  it("counts links, messages, peers per worker and hops", () => {
    const nodes = ["a", "b", "c", "d"];
    expect(graphStats(topologyEdges("directed_ring", nodes), nodes)).toEqual({ links: 4, messages: 4, inDegree: 1, hops: 3 });
    expect(graphStats(topologyEdges("mesh", nodes), nodes)).toEqual({ links: 6, messages: 12, inDegree: 3, hops: 1 });
    expect(graphStats(topologyEdges("learned", nodes, { b: ["a"] }), nodes).hops).toBeNull();
  });
});

describe("agent commands", () => {
  it("attaches the commands that ran each step and its measurement", () => {
    const run = runFixture();
    run.state.experiments[2].group_id = "measure-topology";
    const [topology, sync] = deriveAgentActions(run, [sweepGroup], commandsFixture());
    expect(topology.commands.map((item) => item.action)).toEqual(["optimize_topology"]);
    // The measurement's set-up command belongs to it; the bookkeeping save before the sweep does not.
    expect(topology.measurementCommands.map((item) => item.action)).toEqual(["set_topology", "start_training"]);
    expect(sync.commands).toEqual([]);
  });

  it("prints the payload and summarizes long layer lists", () => {
    const layers = Array.from({ length: 12 }, () => ({ type: "conv2d", filters: 16 }));
    const sent = command(1, "measure_step", "create_initial_model", { architecture: { id: "nas-7", layers } });
    expect(JSON.parse(commandJson(sent, true))).toEqual({ action: "create_initial_model", parameters: { architecture: "‹architecture nas-7 · 12 layers›" } });
    expect(JSON.parse(commandJson(sent, false)).parameters.architecture.layers).toHaveLength(12);
  });
});

describe("topologyEdges", () => {
  it("draws the standard graphs and diffs them by message direction", () => {
    const nodes = ["a", "b", "c", "d"];
    expect(topologyEdges("mesh", nodes)).toHaveLength(6);
    expect(topologyEdges("directed_ring", nodes)).toHaveLength(4);
    expect(topologyEdges("chain", nodes)).toHaveLength(3);
    expect(topologyEdges("star", nodes)).toHaveLength(3);
    const mesh = edgePairs(topologyEdges("mesh", nodes));
    const ring = edgePairs(topologyEdges("directed_ring", nodes));
    expect(topologyEdges("directed_ring", nodes).every((edge) => edgeIn(edge, mesh))).toBe(true);
    expect(topologyEdges("mesh", nodes).filter((edge) => !edgeIn(edge, ring))).toHaveLength(2);
    expect(topologyEdges("learned", nodes, { b: ["a", "c"] })).toEqual([
      { from: "a", to: "b", directed: true },
      { from: "c", to: "b", directed: true },
    ]);
  });
});

describe("prunedArchitecture", () => {
  it("shrinks every hidden conv and dense layer but keeps the classifier", () => {
    const architecture = {
      id: "nas", blocks: 1, channels: 32, kernel_size: 3, model_type: "custom", channel_schedule: [32], block_type: "conv2d",
      head_units: 64, dropout: 0.3, parameter_count: 1000, training: { optimizer: "adam", learning_rate: 0.001, batch_size: 32 },
      layers: [{ type: "conv2d", filters: 32 }, { type: "batch_normalization" }, { type: "dense", units: 64 }, { type: "dense", units: 10 }],
    } as const;
    const pruned = prunedArchitecture(architecture as never, 0.3, "nas-pruned30");
    expect(pruned?.id).toBe("nas-pruned30");
    expect((pruned as unknown as { layers: unknown[] }).layers).toEqual([
      { type: "conv2d", filters: 22 }, { type: "batch_normalization" }, { type: "dense", units: 45 }, { type: "dense", units: 10 },
    ]);
  });
});

describe("AgentDecisionsPage search cards", () => {
  it("explains a NAS that kept the current model and charts the HPO trials", async () => {
    const baselineModel = { id: "seed-baseline", model_type: "custom", layers: [{ type: "conv2d", filters: 32, kernel_size: 3 }, { type: "dense", units: 10 }], training: { optimizer: "adam", learning_rate: 0.001, batch_size: 8 } };
    const run = runFixture();
    run.state.baseline_architecture = baselineModel as never;
    run.state.experiments = [
      experiment("baseline_training", { group_id: "base", architecture: "baseline", parameter_count: 324394, validation_accuracy: 0.6 }),
      experiment("run_nas", { group_id: "nas", kind: "dataset_architecture_search", architecture: "seed-baseline", parameter_count: 324394 }),
      experiment("measure_step", { measures: "run_nas", validation_accuracy: 0.61, accepted: true }),
      experiment("run_hpo", { group_id: "hpo", kind: "hyperparameter_search", architecture: "hpo-adam", hyperparameters: { optimizer: "adam", learning_rate: 0.0003, batch_size: 8 } }),
      experiment("measure_step", { measures: "run_hpo", validation_accuracy: 0.62, accepted: true }),
    ];
    run.events = [];
    const nasGroup = {
      group_id: "nas", kind: "dataset_architecture_search", status: "completed", runs: [], topology: "candidate_sweep",
      selected_architecture: baselineModel,
      federated_stage: [
        { architecture_id: "nas-d3", parameter_count: 29802, nas_seed: false, rounds: 5, federated_global_validation_accuracy: 0.5765 },
        { architecture_id: "seed-baseline", parameter_count: 324394, nas_seed: true, rounds: 5, federated_global_validation_accuracy: 0.634 },
      ],
    } as unknown as ExperimentGroup;
    const hpoGroup = {
      group_id: "hpo", kind: "hyperparameter_search", status: "completed", runs: [], topology: "candidate_sweep",
      selected_hyperparameters: { optimizer: "adam", learning_rate: 0.0003, batch_size: 8 },
      hpo_results: [0.0003, 0.001, 0.003].map((rate, index) => ({
        architecture: { id: `hpo-${index}`, training: { optimizer: "adam", learning_rate: rate, batch_size: 8 } },
        validation_accuracy: [0.539, 0.519, 0.488][index], validation_macro_f1: 0.5, elapsed_seconds: 1,
      })),
    } as unknown as ExperimentGroup;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((input: RequestInfo | URL) => {
        const url = String(input);
        if (url === `${apiUrl}/api/supervisor/runs`) return Promise.resolve({ ok: true, status: 200, json: async () => [run] });
        if (url === `${apiUrl}/api/supervisor/runs/run-1`) return Promise.resolve({ ok: true, status: 200, json: async () => run });
        return Promise.resolve({ ok: false, status: 404, json: async () => ({ detail: "not found" }) });
      }),
    );
    const results = { configuration: {}, active_group_id: null, topologies: {}, groups: [nasGroup, hpoGroup] } as const;
    render(<AgentDecisionsPage token="t" active results={results as never} />);

    const nas = await screen.findByRole("article", { name: "Action 1: Architecture search (NAS)" });
    expect(within(nas).getByText(/NAS kept the current model/)).toBeInTheDocument();
    expect(within(nas).getByText("Same model: the search kept every layer.")).toBeInTheDocument();
    expect(within(nas).getByText(/current model \(seed\)/)).toBeInTheDocument();

    const hpo = screen.getByRole("article", { name: "Action 2: Hyperparameter tuning" });
    expect(within(hpo).getByText(/Hyperparameter trials \(3\)/)).toBeInTheDocument();
    expect(within(hpo).getByText("chosen · 53.9%")).toBeInTheDocument();
    expect(within(hpo).getByText("before")).toBeInTheDocument();
    expect(within(hpo).getAllByText("changed").length).toBeGreaterThan(0);
  });
});

describe("AgentDecisionsPage", () => {
  it("shows each selected action with before and after views", async () => {
    const run = runFixture();
    run.state.experiments[2].group_id = "measure-topology";
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((input: RequestInfo | URL) => {
        const url = String(input);
        if (url === `${apiUrl}/api/supervisor/runs`) return Promise.resolve({ ok: true, status: 200, json: async () => [run] });
        if (url === `${apiUrl}/api/supervisor/runs/run-1`) return Promise.resolve({ ok: true, status: 200, json: async () => run });
        if (url === `${apiUrl}/api/supervisor/runs/run-1/commands`) return Promise.resolve({ ok: true, status: 200, json: async () => commandsFixture() });
        return Promise.resolve({ ok: false, status: 404, json: async () => ({ detail: "not found" }) });
      }),
    );
    const results = { configuration: { rounds: 10, epochs: 5, topology: "directed_ring", dataset_split: "dirichlet_a01" }, active_group_id: null, topologies: {}, groups: [sweepGroup] } as const;
    render(<AgentDecisionsPage token="t" active results={results as never} />);

    const topology = await screen.findByRole("article", { name: "Action 1: Topology optimization" });
    expect(within(topology).getByText("Selected by SLM · qwen3.5-dfl:4b")).toBeInTheDocument();
    expect(within(screen.getByRole("article", { name: "Action 3: Pruning + fine-tune" })).getByText("Selected by SLM")).toBeInTheDocument();
    expect(within(topology).getByText("Kept")).toBeInTheDocument();
    expect(within(topology).getByRole("img", { name: "Directed ring topology" })).toBeInTheDocument();
    expect(within(topology).getByRole("img", { name: "Mesh topology" })).toBeInTheDocument();
    expect(within(topology).getByText("+18.5 points")).toBeInTheDocument();
    expect(within(topology).getByText(/2 candidates/)).toBeInTheDocument();
    // The sweep scorecard ranks the settings by reward and marks the chosen and previous ones.
    expect(within(topology).getByText(/How the sweep chose the topology: 2 settings/)).toBeInTheDocument();
    expect(within(topology).getByText(/No setting brought the weakest worker to 90.0%/)).toBeInTheDocument();
    expect(within(topology).getByText("0.500")).toBeInTheDocument();
    expect(within(topology).getByText("chosen")).toBeInTheDocument();
    expect(within(topology).getByText("before")).toBeInTheDocument();
    // The command the agent sent for the step, and the measurement's commands.
    expect(within(topology).getByText("Command the master sent to the workers for this step")).toBeInTheDocument();
    expect(within(topology).getByText("optimize_topology", { selector: "code" })).toBeInTheDocument();
    expect(within(topology).getByText(/"dimension": "topology"/)).toBeInTheDocument();
    expect(within(topology).getByText("Commands for the equal-budget measurement")).toBeInTheDocument();
    expect(within(topology).getByText("start_training", { selector: "code" })).toBeInTheDocument();

    const sync = screen.getByRole("article", { name: "Action 2: Synchronization optimization" });
    expect(within(sync).getByText("Reverted")).toBeInTheDocument();
    expect(within(sync).getByText("Proposed (reverted)")).toBeInTheDocument();
    expect(within(sync).getByText("Synchronous")).toBeInTheDocument();
    expect(within(sync).getByText("Asynchronous")).toBeInTheDocument();

    const prune = screen.getByRole("article", { name: "Action 3: Pruning + fine-tune" });
    expect(within(prune).getByText(/2\.01× smaller/)).toBeInTheDocument();
    expect(within(prune).getByText("Channels removed")).toBeInTheDocument();
    expect(within(prune).getByText("2.00×")).toBeInTheDocument();
    // Topology cards compare how connected the graphs are.
    expect(within(topology).getAllByText("Models sent / round")).toHaveLength(2);
  });
});
