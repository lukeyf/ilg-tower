"""Matching root-only control for the canonical native ILG experiment.

Frozen copy of ``run_canonical_ilg.py`` with only this docstring and the accepted
CLI depth changed. The root carrier is already supported by build_line_backend:
its vertices, equality and adjacency are those of the original graph. All
initialization, training, normalization, scoring and checkpoint behavior stays
identical to the positive-depth runner.

Keep this entry point separate: the live Fourier experiment hashes the original
runner. Editing that imported file would invalidate existing r=3 resume bindings.
Use --depth 0, a fresh output directory and the usual norm-fast-sorted-readout
profile, seed 100, all 400 pairs and all 32 main/own comparisons. Runtime and
source differences from retained V100 results remain explicitly recorded.
"""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import networkx as nx
import numpy as np
import torch
from torch.nn import functional as F
from ilg_tower import index_graph
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.matrix_backend import MatrixBackendLimits, build_line_backend
from ilg_tower.neural.fast_joint_executor import jointilg3_forward

BASE_PROFILE = dict(hidden_dim=16, output_dim=16, layers=5, hidden_norm="none",
               output_layernorm=True, output_layernorm_eps=1e-5,
               reduction="sine-factorized-with-sorted-readout",
               dtype="float64", activation="sine", frequency=5.0,
               relabelings=32, batch_graphs=32, epochs_max=20,
               learning_rate=1e-4, weight_decay=1e-4, scheduler="ReduceLROnPlateau-default",
               early_stop_loss=0.2, threshold=72.34, checkpoint_layers=True,
               adapter="top-only", seed_policy="preceding-model-construction")
PARTS = {"Basic": (0,60), "Regular": (60,160), "Extension": (160,260),
         "CFI": (260,360), "4-Vertex_Condition": (360,380), "Distance_Regular": (380,400)}

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def source_hash():
    """Bind this worker and every imported local model source to the receipt."""
    files = [Path(__file__), *sorted((ROOT / "src/ilg_tower").rglob("*.py"))]
    return hashlib.sha256(json.dumps({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in files}, sort_keys=True).encode()).hexdigest()


def construct(hidden_norm="none"):
    """Preserve the audited construction and random-number consumption."""
    return JointILG3Encoder(16, 16, layers=5, normalization=hidden_norm,
                           activation_name="sine", activation_frequency=5.)


def profile_for_arm(arm, epochs=20):
    if arm not in ("old-fast", "norm-fast", "norm-fast-sorted-readout"):
        raise ValueError("unknown experiment arm")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    return dict(BASE_PROFILE, hidden_norm="layernorm" if arm == "old-fast" else "none",
                output_layernorm=arm != "old-fast", epochs_max=epochs,
                reduction="sine-factorized-with-" +
                    ("sorted-readout" if arm == "norm-fast-sorted-readout" else "ordinary-readout"),
                experiment_arm=arm)


def score_embeddings(pred):
    """Unmodified raw RPC on the input device, with separate diagnostics.

    In particular, pinv(0) remains zero. Degenerate cases are disclosed and
    never silently replaced with another decision rule.
    """
    if pred.ndim != 2 or len(pred) < 4 or len(pred) % 2:
        raise ValueError("need alternating graph embeddings with at least two relabelings")
    if not torch.isfinite(pred).all():
        raise FloatingPointError("nonfinite prediction")
    D = pred[0::2].T - pred[1::2].T
    mean = D.mean(1).reshape(-1, 1)
    cov = torch.cov(D)
    score = mean.T @ torch.linalg.pinv(cov) @ mean
    diagnostic = dict(mean_difference_norm=float(mean.norm()), covariance_norm=float(cov.norm()),
                      covariance_rank=int(torch.linalg.matrix_rank(cov)),
                      covariance_exactly_zero=bool(torch.count_nonzero(cov) == 0),
                      differences_exactly_constant=bool(torch.equal(D, D[:, :1].expand_as(D))),
                      statistic_device=str(pred.device), statistic_dtype=str(pred.dtype))
    return score, diagnostic


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=("old-fast","norm-fast","norm-fast-sorted-readout"),
                   default="norm-fast-sorted-readout")
    p.add_argument("--epochs",type=int,default=20,help="Maximum epochs; 20 preserves the BREC schedule")
    p.add_argument("--depth",type=int,choices=(0,),required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--pairs",type=int,nargs="+",required=True)
    p.add_argument("--micro-batch",type=int,default=2)
    p.add_argument("--data",default="/root/autodl-tmp/brec-canonical/data/brec_v3.npy")
    p.add_argument("--cache",default="/root/autodl-tmp/brec-canonical/cache/carriers")
    p.add_argument("--out",required=True)
    p.add_argument("--probe",action="store_true",help="Separate nonbenchmark one-comparison capacity probe")
    a=p.parse_args()
    if a.epochs < 1:
        p.error("--epochs must be positive")
    profile = profile_for_arm(a.arm, a.epochs)
    if a.micro_batch < 2 or a.micro_batch % 2 or 32 % a.micro_batch:
        p.error("micro-batch must be an even divisor of32")
    if len(set(a.pairs)) != len(a.pairs) or any(not 0<=k<400 for k in a.pairs):p.error("invalid pairs")
    if a.depth==2 and a.pairs != [380]:p.error("r2 experiment is only pair380")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required; no CPU fallback")
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic=True
    # Retain the runtime's existing FP64 configuration; TF32 cannot affect these FP64 tensors.
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    binding=dict(profile=profile,depth=a.depth,seed=a.seed,micro_batch=a.micro_batch,
                 probe=a.probe,source_sha256=source_hash(),torch=torch.__version__,
                 data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest())
    bp=out/"binding.json"
    if bp.exists() and json.loads(bp.read_text()) != binding:raise RuntimeError("incompatible resume binding")
    if not bp.exists():atomic_json(bp,binding)
    raw=np.load(a.data,allow_pickle=True)
    limits=dataclasses.replace(MatrixBackendLimits(),preferred_device_bytes=30_000_000_000,
                               hard_device_bytes=30_000_000_000,max_cpu_plan_bytes=64_000_000_000,
                               max_dense_order=100_000)
    def carrier(index):
        path=Path(a.cache)/f"d{a.depth}"/f"{index}.npy"
        if path.exists():
            codes=np.load(path)
            if codes.ndim!=2 or codes.shape[0]!=codes.shape[1] or codes.min()<0 or codes.max()>2 or np.any(np.diag(codes)):
                raise ValueError(f"Invalid carrier: {path}")
            return torch.from_numpy(codes)
        g=nx.from_graph6_bytes(raw[index]); graph=index_graph(list(g.edges()),nodes=range(len(g)))
        codes=build_line_backend(graph,depth=a.depth,kind="dense",limits=limits).relations.numpy().astype(np.int8)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(path.name+f".{os.getpid()}.tmp.npy")
        np.save(tmp,codes);os.replace(tmp,path)
        return torch.from_numpy(codes)
    def predict(net,codes,grad):
        z=jointilg3_forward(net,codes.to("cuda").long(),use_checkpoint=grad,
                           sorted_readout=a.arm=="norm-fast-sorted-readout")
        return F.layer_norm(z,z.shape[-1:],eps=1e-5) if profile["output_layernorm"] else z
    built=0
    def build():
        nonlocal built
        built+=1
        return construct(profile["hidden_norm"])
    build()
    for pid in sorted(a.pairs):
        while built < 1+pid:build()
        net=build()
        final=out/f"pair{pid:03d}.json"
        if final.exists():
            old=json.loads(final.read_text())
            if old.get("binding")!=binding or old.get("pair")!=pid or old.get("status")!="complete":
                raise RuntimeError("invalid completed result")
            continue
        net=net.to(device="cuda",dtype=torch.float64)
        optimizer=torch.optim.Adam(net.parameters(),lr=1e-4,weight_decay=1e-4)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
        count=2 if a.probe else 64
        main_c=torch.stack([carrier(k) for k in range(pid*64,pid*64+count)])
        rel_c=None if a.probe else torch.stack([carrier(k) for k in range((pid+400)*64,(pid+400)*64+64)])
        if not a.probe and main_c.shape != rel_c.shape:raise ValueError("Main/reliability carrier shape mismatch")
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        started=time.time();losses=[];step=0
        net.train()
        for epoch in range(1,(1 if a.probe else a.epochs)+1):
            loss_all=0.
            for k in range(0,count,32):
                optimizer.zero_grad();step_loss=0.
                logical=min(32,count-k)
                for j in range(k,k+logical,a.micro_batch):
                    nc=min(a.micro_batch,k+logical-j)
                    pred=predict(net,main_c[j:j+nc],True)
                    target=torch.tensor([-1]*(nc//2),device="cuda")
                    loss=F.cosine_embedding_loss(pred[0::2],pred[1::2],target,margin=0.)*(nc/logical)
                    if not torch.isfinite(pred).all() or not torch.isfinite(loss):raise FloatingPointError("nonfinite training")
                    loss.backward();step_loss+=loss.item()
                if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in net.parameters()):
                    raise FloatingPointError("nonfinite gradient")
                optimizer.step();step+=1;loss_all+=(logical/2)*step_loss
                atomic_json(out/"live.json",dict(pair=pid,depth=a.depth,seed=a.seed,epoch=epoch,
                            optimizer_steps=step,step_loss=step_loss,elapsed_seconds=time.time()-started,
                            updated_unix=time.time(),carrier_order=main_c.shape[-1]))
            loss_all/=count/2;losses.append(loss_all)
            print(json.dumps(dict(pair=pid,epoch=epoch,loss=loss_all,seconds=time.time()-started)),flush=True)
            if loss_all<.2:break
            scheduler.step(loss_all)
        torch.cuda.synchronize()
        training_seconds=time.time()-started
        net.eval()
        def evaluate(codes):
            with torch.no_grad():
                pred=torch.cat([predict(net,codes[j:j+a.micro_batch],False).detach() for j in range(0,len(codes),a.micro_batch)])
                score, diagnostic = score_embeddings(pred)
                return score,pred.cpu(),diagnostic
        score=control=None;diagnostics={}
        if not a.probe:
            score,main_embeddings,diagnostics["main"]=evaluate(main_c)
            control,control_embeddings,diagnostics["reliability"]=evaluate(rel_c)
            ep=out/f"pair{pid:03d}-embeddings.npz"
            tmp=ep.with_name(ep.name+f".{os.getpid()}.tmp.npz")
            np.savez(tmp,main=main_embeddings.numpy(),reliability=control_embeddings.numpy());os.replace(tmp,ep)
        torch.cuda.synchronize()
        finite=bool(a.probe or (torch.isfinite(score).all() and torch.isfinite(control).all()))
        if not finite:raise FloatingPointError("nonfinite evaluation statistic")
        separated=bool(not a.probe and score>72.34 and not torch.isclose(score,control,atol=1e-6))
        reliable=bool(not a.probe and control<72.34)
        record=dict(status="complete",binding=binding,pair=pid,depth=a.depth,seed=a.seed,
                    model="jointilg3",arm=a.arm,training_seconds=training_seconds,part=next(n for n,(s,e) in PARTS.items() if s<=pid<e),
                    carrier_order=main_c.shape[-1],epochs=len(losses),optimizer_steps=step,
                    last_loss=losses[-1],loss_history=losses,seconds=time.time()-started,
                    t2_main=None if a.probe else float(score),t2_reliability=None if a.probe else float(control),
                    separated=separated,reliable=reliable,passed=separated and reliable,finite=finite,
                    diagnostics=diagnostics,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),gpu=torch.cuda.get_device_name(),
                    completed_unix=time.time())
        if not a.probe:
            torch.save({"state_dict":{k:v.detach().cpu() for k,v in net.state_dict().items()},"binding":binding},out/f"pair{pid:03d}-weights.pt")
        atomic_json(final,record)
        print(json.dumps(record,allow_nan=False),flush=True)
        del net,optimizer,scheduler,main_c,rel_c,pred,loss
        torch.cuda.empty_cache()

if __name__=="__main__":main()
