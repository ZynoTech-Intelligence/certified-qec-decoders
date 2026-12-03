# Attack, Certify, Guard: code

Code for the paper "Attack, Certify, Guard: Worst-Case Reliability of Neural Quantum Error Correction Decoders" (Zynotech Intelligence).

It checks whether a decoder corrects every small set of faults (exact certificate), searches for the sets it gets wrong (attacks), and adds a guard that provably fixes them for any decoder.

## Layout

| Path | What it is |
|---|---|
| `src/qecrobust/dem.py` | Stim circuits and the fault model (H, L, priors) |
| `src/qecrobust/certify.py` | Exhaustive effective-distance certificate |
| `src/qecrobust/attack.py` | Random search and simulated annealing over fault sets |
| `src/qecrobust/guard.py` | Exact guard: lookup of all syndromes of at most t faults |
| `src/qecrobust/guard3.py` | Meet-in-the-middle guard for t = 3 (d = 7) |
| `src/qecrobust/gnn.py` | Our small GNN decoder (sanity check only) |
| `src/qecrobust/lange.py` | Wrapper for Lange et al.'s published GNN (their code, one exact k-NN replacement) |
| `src/qecrobust/nvidia.py` | Wrapper for NVIDIA's published pre-decoders (their code imported unchanged) |
| `experiments/` | One script per result; see below |
| `results/` | JSON outputs (certificates, failing fault sets, curves) |
| `figures/` | Paper figures (pdf and png) |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

External decoders (not included; downloaded into `external/`):

```bash
# Lange et al. weights, commit 15d8443 (MIT)
mkdir -p external/lange_models
for d in 3 5 7; do
  curl -L -o external/lange_models/d${d}_d_t_${d}.pt \
    https://raw.githubusercontent.com/LangeMoritz/GNN_decoder/15d8443bedf7862ef72ec1b5239ecd01163eb8d6/models/circuit_level_noise/d${d}/d${d}_d_t_${d}.pt
done
# NVIDIA code (commit 8eaf579, Apache 2.0) and weights (NVIDIA Open Model License, needs a Hugging Face login)
git clone https://github.com/nvidia/ising-decoding external/ising-decoding
git -C external/ising-decoding checkout 8eaf5797cf578e770af631ca422f79dc2d71a6ca
.venv/bin/hf auth login
.venv/bin/hf download nvidia/Ising-Decoder-SurfaceCode-1-Fast --local-dir external/nvidia_models
.venv/bin/hf download nvidia/Ising-Decoder-SurfaceCode-1-Accurate --local-dir external/nvidia_models
```

## Reproducing the paper

| Paper item | Script | Time (RTX 2050) |
|---|---|---|
| Certifier check on MWPM (Sec. 6.1) | `experiments/01_certify_mwpm.py` | seconds |
| Lange validation vs MWPM (Sec. 5) | `experiments/05_validate_lange.py --d 5` | 1 min |
| Table 2 certificates | `experiments/06_certify_lange.py --d 3/5/7 --w_max 2` | 3 s / 3 min / 45 min |
| Table 3 guard cost, d=5 | `experiments/07_floor_and_guard.py` | 10 min |
| Attack recall, Fig. 5 | `experiments/09_attack_lange.py` | 20 min |
| d=7 guard, triples, Table 3 | `experiments/11_guard3_d7.py` | 30 min |
| Failure spectrum | `experiments/12_failure_spectrum.py --d 5`, `--d 7`, then `--d 7 --M 2000000 --wlist 4/5/6 --tag _big_w4/5/6` | hours |
| Failing triples at d=7 | `experiments/15_collect_triples_d7.py` | 40 min |
| Fig. 4 curves with 95% bands | `experiments/13_exact_floor_curves.py`, then `experiments/14_ler_curves_with_ci.py` | minutes |
| NVIDIA validation | `experiments/10_validate_nvidia.py` | minutes |
| NVIDIA pairs, Table 4 | `experiments/16_nvidia_overlap.py` (d=5), `experiments/17_nvidia_overlap_d.py 7` | 10 min / hours |
| Figures | `experiments/fig_ler_and_attack.py`, `experiments/fig_schematic_and_lattice.py` | seconds |
| Our own GNN (Appendix B) | `experiments/02_train_gnn.py --d 3 --steps 20000 --seed 1`, then `03_certify_gnn.py` | 5 min |

Seeds are fixed in every script. Logs go to `logs/`.

## Licence

MIT, copyright Zynotech Intelligence. External code and weights keep their own licences.
