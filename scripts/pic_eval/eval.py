#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys
from pathlib import Path
from textwrap import dedent
base_path = Path(__file__).resolve().parents[2]
sys.path.append(str(base_path))

import argparse
import torch
import torch.distributed as dist
import numpy as np
import cupy as cp

from operator_learning.utils.misc import readConfig
from training.train_fno import FourierNeuralOperator
from pic_plotter import PICVisualizer
import plot_diagnostics as PD


def _to_float(v):
    """Scalar from a float, numpy/cupy 0-d array or torch tensor."""
    if hasattr(v, "detach"):                                   # torch
        v = v.detach().cpu().numpy()
    elif hasattr(v, "get") and not isinstance(v, (np.ndarray, dict)):   # cupy
        v = v.get()
    return float(np.asarray(v))


def save_diagnostics(fname, kind, args, time_acc_ms=None, **series):
    """
    Save the diagnostic time series of one run (NEOPIC prediction or reference)
    to an npz file and return them as a dict that the plotting functions of
    plot_diagnostics.py accept. Series that are None or empty (e.g. Ey and Ez
    in 1D, momentum for the cyclotron case) are skipped.
    """
    rec = {}
    for key, val in series.items():
        if val is None or len(val) == 0:
            continue
        rec[key] = np.array([_to_float(v) for v in val], dtype=np.float64)
    rec.update(kind=kind, ref=args.ref, nParticle=int(args.nParticle), dim=int(args.dim),
               testCase=args.testCase, dt=float(args.dt), T=float(args.T),
               kc=float(args.kc), alpha=float(args.alpha), runId=int(args.runId))
    if time_acc_ms is not None:
        rec["time_acc_ms"] = float(time_acc_ms)
    if getattr(args, "tTrain", None) is not None:
        rec["t_train"] = float(args.tTrain)
    os.makedirs(os.path.dirname(str(fname)), exist_ok=True)
    np.savez(fname, **{k: np.asarray(v) for k, v in rec.items()})
    print(f"saved {fname}")
    return rec

# -----------------------------------------------------------------------------
# Script parameters
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description='Evaluate a PIC FNO model',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument(
    "--kc", default="0.5", type=float, help="wave vector")
parser.add_argument(
    "--NG", default="32", type=int, help="number of grid points")
parser.add_argument(
    "--T", default="20", type=float, help="Time")
parser.add_argument(
    "--dt", default="0.05", type=float, help="timestep")
parser.add_argument(
    "--alpha", default="0.05", type=float, help="pertubation")
parser.add_argument(
    "--Vt", default=1, type=float, help="thermal velocity")
parser.add_argument(
    "--nParticle", default="50", type=int, help="number of simulation particles")
parser.add_argument(
    "--Qm", default="-1", type=float, help="charge per mass")
parser.add_argument(
    "--checkpoint", default=None, help="model checkpoint")
parser.add_argument(
    "--runId", default="1",type=int,  help="run index")
parser.add_argument(
    "--imgExt", default="png", help="extension for figure files")
parser.add_argument(
    "--evalDir", default="eval", help="directory to store the evaluation results")
parser.add_argument(
    "--dim", default="1", type=int, help="dimension")
parser.add_argument(
    "--predOnly", action="store_true", help="Perform only ML predictions without reference results")
parser.add_argument(
    "--testCase", default="strongLandau", help="Choose the test case among weakLandau, strongLandau, tsi or bti")
parser.add_argument(
    "--ref", default="pic", help="Choose the reference numerical scheme pic or pif")
parser.add_argument(
    "--model_dtype", type=str, default="float32", 
    help="Model dtype for layers except FNO_DSE layer, options['float32', 'float64'] ")
parser.add_argument(
    "--fno_dtype", type=str, default="float32", 
    help="FNO_DSE Layer dtype, options['float32', 'float64'] ")
parser.add_argument(
    "--tp_size", type=int, default=1,
    help="input particle sharding for inference,\
    default 1 = no parallelism. Must equal WORLD_SIZE when launched with torchrun")
parser.add_argument(
    "--bhFile", default=None,
    help="HDF5 file of the Barnes-Hut (PEPC) reference run (pos_bh, vel_bh, Eout_bh); "
         "needed for testCase cyclotron (initial particles) and for ref bh")
parser.add_argument(
    "--v0AtMinusHalf", default=False, type=lambda s: str(s).lower() not in ("0", "false", "no"),
    help="explicit push: the initial velocity is v^{-1/2} as in PEPC (full first step); "
         "False: v^0, half first step (second-order Boris/leapfrog)")
parser.add_argument(
    "--tf32", default=True, type=lambda s: str(s).lower() not in ("0", "false", "no"),
    help="NEOPIC inference with TF32 matrix multiplications (GPUs with compute capability >= 8.0); "
         "false: full FP32")
parser.add_argument(
    "--pifNufftTol", default=1e-12, type=float,
    help="relative NUFFT tolerance of the PIF reference solver (1e-6 was used for the timings)")
parser.add_argument(
    "--pifShapeOrder", default=2, type=int,
    help="periodic PIF reference: order of the shape function sinc^order in Fourier space, "
         "2 = CIC, 4 = higher order (high-fidelity reference)")
parser.add_argument(
    "--ml_time_int", default="explicit", help="Choose explicit or implicit time integration for NEOPIC")
parser.add_argument(
    "--implicitTheta", default=0.5, type=float,
    help="implicit NEOPIC: theta scheme, 0.5 = implicit midpoint (Crank-Nicolson), 1.0 = backward Euler")
parser.add_argument(
    "--implicitPrecond", default=True, type=lambda s: str(s).lower() not in ("0", "false", "no"),
    help="implicit NEOPIC: physics-based block preconditioner for GMRES")
parser.add_argument(
    "--implicitVerbose", default=True, type=lambda s: str(s).lower() not in ("0", "false", "no"),
    help="implicit NEOPIC: per-iteration output (True) or one summary line per step without extra JVPs (False)")
parser.add_argument(
    "--implicitRestart", default=10, type=int,
    help="implicit NEOPIC: GMRES restart length (CuPy runs a full cycle before checking convergence)")
parser.add_argument(
    "--implicitGmresTol", default=None, type=float,
    help="implicit NEOPIC: fixed relative GMRES tolerance; default: adaptive max(1e-6, min(1e-2, ||F_k||/||F_0||))")
parser.add_argument(
    "--implicitWp2", default=None, type=float,
    help="implicit NEOPIC: plasma frequency^2 for the preconditioner (default: estimated each step)")
parser.add_argument(
    "--tTrain", default=None, type=float,
    help="end of the training time horizon (t omega_p), shown in the diagnostic plots")
parser.add_argument(
    "--snapshots", action="store_true",
    help="cyclotron: save binned density/field snapshots (fixed axes and colour scales)")
parser.add_argument(
    "--saveEvery", default=0, type=int,
    help="write x, v (time-centred) and E of every saveEvery-th step to the HDF5 output; <= 0 disables it")
parser.add_argument(
    "--snapEvery", default=100, type=int, help="snapshot interval in steps (the last step is always saved)")
parser.add_argument(
    "--snapExtent", default=0.3, type=float, help="snapshot half-width around the cloud centre")
parser.add_argument(
    "--snapBins", default=512, type=int, help="snapshot bins per direction")
parser.add_argument(
    "--snapRhoRange", default=None, type=float, nargs=2, help="colour range of the density n/N")
parser.add_argument(
    "--snapEmax", default=None, type=float, help="colour range +-Emax of the field snapshots")
parser.add_argument(
    "--config", default=None, help="configuration file")
args = parser.parse_args()


evalConfig = None
config = None
if args.config is not None:
    config = readConfig(args.config)
    if "eval" in config:
        args.__dict__.update(**config["eval"])
        evalConfig = config.get("eval")
    if "train" in config and "checkpoint" in config["train"]:
        args.checkpoint = config.train.checkpoint
        if isinstance(args.checkpoint, str) and args.checkpoint != "None":
            # relative to the working directory, not to trainDir
            args.checkpoint = os.path.abspath(args.checkpoint)
        if "trainDir" in config.train:
            FourierNeuralOperator.TRAIN_DIR = config.train.trainDir
if args.model_dtype == 'float32':
    model_dtype = torch.float32
else:
    model_dtype = torch.float64
if args.fno_dtype == 'float32':
    fno_dtype = torch.float32
else:
    fno_dtype = torch.float64
device = 'cuda' if torch.cuda.is_available() else 'cpu'
device_name = torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'
checkpoint = args.checkpoint
dim = args.dim
predOnly = args.predOnly

world_size = int(os.getenv('WORLD_SIZE', '1'))
tp_size = args.tp_size

# inference particle sharding
if tp_size > 1:
    assert world_size == tp_size, f"tp_size={tp_size} must be the same as WORLD_SIZE={world_size}"
    gpus_per_node = config.parallel_strategy.get('gpus_per_node', 4)
    infer_parallel_strategy = {
        "gpus_per_node": gpus_per_node,
        "ddp": True,
        "tp": True,
        "tp_size": tp_size,
    }
else:
    infer_parallel_strategy = None

if checkpoint is not None:
    fno_model = FourierNeuralOperator(
        checkpoint=checkpoint,
        eval_only=True,
        device=device,
        data_class='pic',
        model_dtype=model_dtype,
        fno_dtype=fno_dtype,
        parallel_strategy=infer_parallel_strategy,
        evalConfig=evalConfig
    )
    fno_model.tf32 = bool(args.tf32)
    print(f"NEOPIC inference with TF32: {fno_model.tf32}")
    # extract TP params to later pass into PICVisualizer
    if fno_model.TP_enabled:
        tp_rank = fno_model.tp_rank     # local rank in TP group
        tp_size = fno_model.tp_size
        tp_mesh = fno_model.tp_mesh     # same mesh always gets reused
    else:
        tp_rank, tp_size, tp_mesh = 0, 1, None
else:
    fno_model = None
    tp_rank, tp_size, tp_mesh = 0, 1, None

seed = 152 + tp_rank * 100
torch.manual_seed(seed)
np.random.seed(seed)
cp.random.seed(seed)
torch.cuda.manual_seed_all(seed)

def run_case(args, testCase):
    """Run the prediction and/or the reference for one test case and write the
    diagnostics (npz), the figures and the markdown summary to args.evalDir."""
    vis = PICVisualizer(args, tp_rank=tp_rank, tp_size=tp_size, tp_mesh=tp_mesh)

    EextPred = EextRef = None   # external potential energy (Penning trap only)
    cycPred, cycRef = {}, {}    # cyclotron: Lcan, Rrms, EerrPIC
    speedup = 1
    if fno_model is not None:
        posPred, velPred, wPred, EnergyPred, EkPred, EpPred, pPred, ExpPred, EypPred, EzpPred, timePred = vis.picND(ml_acc=True, model=fno_model, data_file=config.data.dataFile)
        EextPred = list(vis.Eext) if testCase == "penning" else None
        cycPred = vis.cyclotron_series()
        phase_spacePred = None
    else:
        EnergyPred = EkPred = EpPred = pPred = None
        ExpPred = EypPred = EzpPred = timePred = phase_spacePred = None

    if predOnly is False and tp_rank == 0:
        posRef, velRef, wRef, EnergyRef, EkRef, EpRef, pRef, ExpRef, EypRef, EzpRef, timeRef = vis.picND(ml_acc=False)
        EextRef = list(vis.Eext) if testCase == "penning" else None
        cycRef = vis.cyclotron_series()
        phase_spaceRef = None
    else:
        EnergyRef = EkRef = EpRef = pRef = None
        ExpRef = EypRef = EzpRef = timeRef = phase_spaceRef = None

    if tp_rank != 0:
        return

    # -------------------------------------------------------------------------
    # Save diagnostics (prediction and reference in separate files), then plot
    # them. The figures can be remade later without rerunning, with
    # plot_diagnostics.py.
    # -------------------------------------------------------------------------
    diag_dir = vis.eval_dir / "diagnostics"
    tag = f"{testCase}_{args.ref}_N{args.nParticle}_run{args.runId}"
    recPred = recRef = None
    if fno_model is not None:
        recPred = save_diagnostics(diag_dir / f"pred_{tag}.npz", "pred", args, time_acc_ms=timePred,
                                   energy=EnergyPred, Ek=EkPred, Ep=EpPred, momentum=pPred,
                                   Ex=ExpPred, Ey=EypPred, Ez=EzpPred, Eext=EextPred, **cycPred)
    if predOnly is False:
        recRef = save_diagnostics(diag_dir / f"ref_{tag}.npz", "ref", args, time_acc_ms=timeRef,
                                  energy=EnergyRef, Ek=EkRef, Ep=EpRef, momentum=pRef,
                                  Ex=ExpRef, Ey=EypRef, Ez=EzpRef, Eext=EextRef, **cycRef)

    figs = PD.plot_all(recPred, recRef, str(vis.eval_dir), tag=f"run{args.runId}", ext=args.imgExt)
    energy = figs["energy"]
    conserv_error = figs["conservation"]

    HEADER = dedent("""
    # FNO evaluation for PIC in {dim}D on {device}

    ## Simulation Configuration

    | Parameter | Value |
    |-----------|-------|
    {rows}
    """)

    # Convert dict into Markdown table rows
    rows = "\n".join([f"| {k:<12} | {v} |" for k, v in args.__dict__.items()])

    op = os.path
    with open(op.dirname(op.abspath(op.realpath(__file__)))+"/eval_template.md") as f:
        TEMPLATE = f.read()

    summary = open(f"{args.evalDir}/eval_run{args.runId}.md", "w")
    summary.write(HEADER.format(dim=dim, device=device_name, rows=rows))

    if phase_spaceRef is not None:
        TEMPLATE += f"- [Phase space Ref]({phase_spaceRef})\n"
    if phase_spacePred is not None:
        TEMPLATE += f"- [Phase space Pred]({phase_spacePred})\n"

    TEMPLATE += f"\nAverage time for Accleration per timestep in PIC (millisec): {timeRef}\n"

    if timePred is not None and timeRef is not None:
        speedup = round(timeRef/timePred, 3)
        TEMPLATE += f"Average Inference time for Accleration using FNO (millisec): {timePred}\n"
        TEMPLATE += f"Speed up PIC/FNO: {speedup}\n"

    summary.write(TEMPLATE.format(
            dim=dim,
            device=device,
            energy=energy,
            conserv_errors=conserv_error,
            landau_decay=None,
            phase_spaceRef=phase_spaceRef,
            phase_spacePred=phase_spacePred,
            growth_rate=None,
            timeRef=timeRef,
            timePred=timePred,
            speedup=speedup
            ))
    summary.close()


# Several test cases in one config (section testCases, each with its own
# parameters and evalDir/<case>), or a single test case from the eval section
# and the command line.
if config is not None and "testCases" in config:
    for tc in config["testCases"]:
        args.__dict__.update(**config["testCases"][tc])
        args.evalDir = f"{config.eval.evalDir}/{tc}"
        args.testCase = tc
        run_case(args, tc)
else:
    run_case(args, args.testCase)

if dist.is_initialized():
    dist.destroy_process_group()
