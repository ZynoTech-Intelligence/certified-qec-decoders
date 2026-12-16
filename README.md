<div align="center">

<a href="https://zynotech.io"><img src="assets/zynotech_wordmark.png" width="280" alt="ZynoTech"></a>

# Certified Training Removes Low-Weight Failures of Neural Quantum Error Correction Decoders

**Kazi Mahathir Rahman** · **Kazi Yeasir Arafat**

ZynoTech Intelligence

[![arXiv](https://img.shields.io/badge/arXiv-2612.11630-b31b1b.svg)](https://arxiv.org/abs/2612.11630)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Stim](https://img.shields.io/badge/simulator-Stim-orange.svg)](https://github.com/quantumlib/Stim)

</div>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview: syndrome, neural decoder, exact audit, two fixes, result">
</p>

## TL;DR

A surface code of distance *d* promises to correct **every** set of up to *t* = ⌊(*d*−1)/2⌋ faults. Neural decoders are judged by average error rates, which cannot show whether they keep this promise. We check it **exactly**, by enumerating every single fault and every pair of faults of the circuit's detector error model, and we find that published neural decoders break it. We then give two fixes:

- **Certified training:** adversarial training whose inner search is exact enumeration and whose stopping rule is the certificate. It removes every failing pair.
- **A lookup guard:** answers from a table for syndromes of up to *t* faults. It provably restores the full guarantee for **any** decoder.

## Key results

| Finding | Result |
|---|---|
| Lange et al. GNN, *d* = 5 | fails on **27 of 1.4 million** fault pairs |
| Lange et al. GNN, *d* = 7 | fails on **8 of 18.1 million** fault pairs |
| NVIDIA pre-decoders, *d* = 5 | fail on **hundreds** of fault pairs |
| Low-noise consequence (*d* = 7) | GNN worse than matching below *p* ≈ 2.4×10⁻⁴ (95% interval 2.2 to 2.7×10⁻⁴) |
| Attacks (best of seven searches, *d* = 5) | find only **81%** of the failing pairs |
| Certified training, GNN | 0 failing pairs in **5/5** seeds at *d* = 5 (full guarantee) and **3/3** at *d* = 7 (pairs only) |
| Certified training, NVIDIA | 0 failing pairs in **3 of 4** runs, at up to 5.5% more held-out failures |
| Plain fine-tuning (control) | 30 or more failing pairs left in every completed seed |
| Guard on the released *d* = 7 GNN | **0.50×** matching's logical error rate at *p* = 2×10⁻⁴ (95% interval 0.45 to 0.55) |

<p align="center">
  <img src="assets/failing_pairs.png" width="55%" alt="Failing pairs before and after certified training">
</p>

## What is in this repository

| Path | Contents |
|---|---|
| `src/qecrobust/dem.py` | Stim circuits and the fault model (detector matrix, observables, priors) |
| `src/qecrobust/certify.py` | Exact certificate: enumerates every set of up to *w* faults |
| `src/qecrobust/attack.py` | Random search and margin-guided simulated annealing over fault sets |
| `src/qecrobust/guard.py` | Exact guard: lookup of all syndromes of at most *t* faults |
| `src/qecrobust/guard3.py` | Meet-in-the-middle guard for *t* = 3 (*d* = 7) |
| `src/qecrobust/lange.py` | Wrapper for the published GNN of Lange et al. |
| `src/qecrobust/nvidia.py` | Wrapper for NVIDIA's published pre-decoders (their code, imported unchanged) |
| `src/qecrobust/gnn.py` | A small GNN of our own, used only as a sanity check |
| `experiments/` | One script per result in the paper (see [Reproducing the paper](#reproducing-the-paper)) |
| `results/` | JSON outputs: certificates, **complete lists of failing fault sets**, training logs, curves and statistics |

All data is simulated with Stim; no private data is used. Trained weights of the certified networks are not included, but every run is reproducible from its script and fixed seed.

## Setup

Tested with Python 3.12 on a laptop GPU (NVIDIA RTX 2050, 4 GB).

```bash
git clone https://github.com/ZynoTech-Intelligence/certified-qec-decoders
cd certified-qec-decoders
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The decoders we test are third-party and are downloaded into `external/` (not redistributed here):

```bash
# Lange et al. weights (MIT), commit 15d8443
mkdir -p external/lange_models
for d in 3 5 7; do
  curl -L -o external/lange_models/d${d}_d_t_${d}.pt \
    https://raw.githubusercontent.com/LangeMoritz/GNN_decoder/15d8443bedf7862ef72ec1b5239ecd01163eb8d6/models/circuit_level_noise/d${d}/d${d}_d_t_${d}.pt
done

# NVIDIA code (Apache 2.0, commit 8eaf579) and weights (NVIDIA Open Model License; needs a Hugging Face login)
git clone https://github.com/nvidia/ising-decoding external/ising-decoding
git -C external/ising-decoding checkout 8eaf5797cf578e770af631ca422f79dc2d71a6ca
.venv/bin/hf auth login
.venv/bin/hf download nvidia/Ising-Decoder-SurfaceCode-1-Fast --local-dir external/nvidia_models
.venv/bin/hf download nvidia/Ising-Decoder-SurfaceCode-1-Accurate --local-dir external/nvidia_models
```

## Quick start

Certify the released *d* = 5 GNN of Lange et al. against every single fault and every pair (about 3 minutes on the laptop GPU):

```bash
.venv/bin/python experiments/06_certify_lange.py --d 5 --w_max 2
```

The output lists the failing pairs; the paper's run is stored in `results/cert_lange_d5.json`.

Run certified training on it (one seed):

```bash
.venv/bin/python experiments/40_certified_train.py --d 5 --arm certified --seed 0
```

## Reproducing the paper

Every number in the paper comes from one script with a fixed seed. Logs go to `logs/`.

| Paper item | Script |
|---|---|
| Certifier check on matching | `01_certify_mwpm.py` |
| Validation of the Lange GNN | `05_validate_lange.py` |
| Certificates (*d* = 3, 5, 7) | `06_certify_lange.py --d 3/5/7 --w_max 2` |
| Full failing-pair lists | `07_floor_and_guard.py`, `08_floor_d7.py`, `16_nvidia_overlap.py`, `17_nvidia_overlap_d.py 7` |
| Failing-set breakdown | `19_analyze_failing_sets.py` |
| Failure spectrum, error-rate curves | `12_failure_spectrum.py`, `35_ler_curves_v3.py` |
| Direct stratified simulation near the crossover | `31_stratified_d7.py`, `31b_stratified_analysis.py`, `31c_crossover_ci.py` |
| Attack recall | `33_attack_eval.py`, `33b_attack_analysis.py`, `33c_triples_merge.py` |
| Attack baselines (relaxation, policy gradient, cross-entropy) | `43_attack_baselines.py`, `43b_baselines_analysis.py` |
| Certified vs attack-only training | `40_certified_train.py`, `40_run_all.sh`, `40b_run_long.sh`, `45_certtrain_summary.py` |
| Plain fine-tuning and attack-only controls | `40_certified_train.py --arm plain`, `50_phase4_chain.sh`, `51_eval_plain_rounds.py` |
| Stratified simulation of certified *d* = 7 models | `44_stratified_certified.py`, `49_strat_flags.py` |
| Statistics (Holm, Fisher, McNemar, paired bootstrap) | `53_phase4_stats.py`, `58_triple_mcnemar.py`, `65_payoff_onesource.py` |
| Certified training of NVIDIA's pre-decoders | `52_nvidia_certtrain.py`, `54_nv_chain.sh`, `57_nvtrain_summary.py` |
| Triples on certified *d* = 7 models | `46_certified_triples_d7.py`, `63_triple_chao2_ci.py` |
| Guard at *d* = 7 (meet-in-the-middle) | `11_guard3_d7.py` |
| Guard against an always-wrong network | `25_guard3_adversarial.py` |
| Guard cost per shot | `26_guard_per_shot.py`, `26b_guard_per_shot_table.py` |
| Released GNN with the guard | `61_released_flags.sh`, `64_released_guard_paired.py` |
| Guard under noise-model mismatch | `42_guard_mismatch.py`, `42b_guard_crosstalk.py` |
| Matching with NVIDIA's edge weights | `38_nvidia_pymatching_weights.py` |
| Exact circuit distance | `24_exact_distance.py`, `29_distance_d3.py` |
| Timing | `30_timing.py`, `30b_timing_table.py` |
| Determinism checks | `27_determinism.py`, `37_nvidia_determinism.py`, `60_cpu_gpu_diff.py` |

The full table, with the paper's section and table numbers, is in the reproducibility appendix of the paper.

## Limitations

- Certificates and the guard cover only the faults in the noise model. Unmodelled faults (crosstalk, leakage) are outside the guarantee.
- At *d* = 7, certified training certifies pairs only; triples are not certified.
- The training experiments are small: two architectures, 3 to 5 seeds, no hyperparameter sweep.
- Everything is simulated; no hardware data is used.

## Citation

Paper: [arXiv:2612.11630](https://arxiv.org/abs/2612.11630)

```bibtex
@misc{rahman2026certified,
  title         = {Certified Training Removes Low-Weight Failures of Neural Quantum Error Correction Decoders},
  author        = {Rahman, Kazi Mahathir and Arafat, Kazi Yeasir},
  year          = {2026},
  eprint        = {2612.11630},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.11630}
}
```

## Acknowledgements

We thank the authors of the decoders we tested for releasing their models: the GNN decoder of Lange et al. ([LangeMoritz/GNN_decoder](https://github.com/LangeMoritz/GNN_decoder)) and NVIDIA's pre-decoders ([nvidia/ising-decoding](https://github.com/nvidia/ising-decoding)). Circuits are simulated with [Stim](https://github.com/quantumlib/Stim) and matched with [PyMatching](https://github.com/oscarhiggins/PyMatching).

## License

The code in this repository is released under the [MIT License](LICENSE). External code and model weights keep their own licences.

## Contact

Kazi Mahathir Rahman: mahathir@zynotech.io · Kazi Yeasir Arafat: yeasir@zynotech.io
