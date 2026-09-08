"""Bounded CPU diagnostic of the tower's native joint-message sine model.

No training or production edits. The final normalized output is reported as
an additional diagnostic, not silently inserted into the production adapter.
"""

import signal
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments._provenance import atomic_write_json, runtime_metadata, source_manifest
from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph
from experiments.neural.audit_trained_pair import AuditConfig, numerical_metrics
from experiments.neural.train_brec import relabel, stable_seed
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.matrix_backend import build_line_backend, root_graph_digest
from ilg_tower.neural.universal_adapter import UniversalLineAdapter


def main():
    root = Path(__file__).resolve().parents[2]
    destination = Path(__file__).with_suffix(".json")
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(4)
    started = perf_counter()
    graphs = tuple(to_indexed_graph(graph) for graph in load_brec_artifact()[333])
    seed = stable_seed("brec-model-v1", 100, 333)
    torch.manual_seed(seed)
    options = {
        "hidden_dim": 32,
        "output_dim": 8,
        "layers": 5,
        "activation_name": "sine",
        "activation_frequency": 5.0,
        "normalization": "none",
        "readout_layers": "all",
        "checkpoint_layers": False,
        "checkpoint_chunks": False,
        "pair_chunk_size": 256,
        "replacement_chunk_size": 512,
    }
    model = UniversalLineAdapter(JointILG3Encoder(**options), 3, "general").double().eval()
    weight_hash = sha256()
    for name, tensor in model.state_dict().items():
        weight_hash.update(name.encode())
        weight_hash.update(tensor.detach().contiguous().numpy().tobytes())
    record = {
        "schema": "ilg-joint-sine5-exploratory-forward-diagnostic-v1",
        "status": "running",
        "pair_index": 333,
        "line_depth": 3,
        "encoder_options": options,
        "adapter": "general",
        "adapter_output_dim": 16,
        "device": "cpu",
        "dtype": "float64",
        "torch_threads": torch.get_num_threads(),
        "model_seed": seed,
        "state_dict_sha256": weight_hash.hexdigest(),
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "root_digests": [root_graph_digest(graph) for graph in graphs],
        "training_steps": 0,
        "maximum_seconds": 180,
        "scope": (
            "one-seed initialization diagnostic of the tower's native factored joint model; "
            "not a previous-work reproduction, trained result, or BREC RPC score"
        ),
        "permutation_audit": None,
        "initial_outputs": [],
        "forward_seconds": [],
        "source_manifest": source_manifest(
            [
                Path(__file__),
                "experiments/neural/train_brec.py",
                "experiments/brec/common.py",
                "experiments/neural/audit_trained_pair.py",
                "src/ilg_tower/neural/joint_ilg3.py",
                "src/ilg_tower/neural/layers.py",
                "src/ilg_tower/neural/backbones.py",
                "src/ilg_tower/neural/matrix_backend.py",
                "src/ilg_tower/neural/universal_adapter.py",
                "src/ilg_tower/graphs.py",
            ],
            root=root,
        ),
        "previous_work_sources": source_manifest(
            [
                "ilg_wl/models/layers.py",
                "ilg_wl/models/classifiers.py",
                "experiments/neural_expressivity/brec_profiles.py",
            ],
            root=root.parent / "ilg-wl",
        ),
        "runtime": runtime_metadata(),
        "torch_version": str(torch.__version__),
    }

    def timed_out(signum, frame):
        raise TimeoutError("bounded exploratory CPU run reached180seconds")

    def forward(graph):
        before = perf_counter()
        top = build_line_backend(graph, depth=3, kind="dense")
        initial = build_line_backend(graph, depth=0, kind="dense")
        with torch.no_grad():
            output = model(graph, top, initial)
        record["forward_seconds"].append(perf_counter() - before)
        return output

    old_handler = signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(180)
    try:
        outputs = []
        for graph in graphs:
            output = forward(graph)
            outputs.append(output)
            record["initial_outputs"].append(output.tolist())
            atomic_write_json(destination, record)
            print(
                "completed_initial_graph", len(outputs), record["forward_seconds"][-1], flush=True
            )
        record["initial_metrics"] = numerical_metrics(
            outputs[0].unsqueeze(0),
            outputs[1].unsqueeze(0),
            config=AuditConfig(),
            below_exact_minimum=False,
        )
        normalized = [torch.nn.functional.layer_norm(output, (16,), eps=1e-5) for output in outputs]
        record["affine_free_output_layernorm_initial_metrics"] = numerical_metrics(
            normalized[0].unsqueeze(0),
            normalized[1].unsqueeze(0),
            config=AuditConfig(),
            below_exact_minimum=False,
        )
        print("initial_metrics", record["initial_metrics"], flush=True)
        atomic_write_json(destination, record)
        if record["initial_metrics"]["large_cross_graph_gap"]:
            rng = np.random.default_rng(20260908)
            cohorts = []
            for graph in graphs:
                samples = [forward(relabel(graph, rng.permutation(graph.order))) for _ in range(2)]
                cohorts.append(torch.stack(samples))
            record["permutation_audit"] = numerical_metrics(
                *cohorts, config=AuditConfig(permutations=2), below_exact_minimum=False
            )
            record["permutation_audit"].update(permutations_per_graph=2, seed=20260908)
        record["status"] = "completed"
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__, error=str(error))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
        record["elapsed_seconds"] = perf_counter() - started
        atomic_write_json(destination, record)
    print(destination, record["status"], record.get("permutation_audit"), flush=True)


if __name__ == "__main__":
    main()
