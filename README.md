# QMAS — A Resilient, Synchronization-Free Detection Swarm

**Distributed fault and cyber-attack detection for oil, gas, and mining facilities — built to keep working when the network, the clock, and the control center are gone.**

Every number in this project is reproduced by the released code on the real Tennessee Eastman benchmark. Nothing here is generated; it is engineered and verified.

---

## What this is

QMAS is a distributed monitoring swarm for critical industrial facilities. Conventional process monitoring assumes a working network and a central computer — exactly the things that fail first in a fire, an explosion, or a cyber-attack. QMAS removes those assumptions: it is a swarm of small sensor nodes, each a complete detector on its own, with **no network, no shared clock, and no center to destroy**.

## The six proven results

All measured on the real Tennessee Eastman process benchmark (20 faults, honest train/test split, 5% false-alarm rate). Run `qmas.py` to reproduce every one.

| Capability | Result |
|---|---|
| **Distributed detection** | 94.7% of detectable faults (matches a classical detector at 97.0% — stated openly, no superiority claimed) |
| **Resilient architecture** | retains **97%** of performance after 50% of nodes are destroyed, vs **78%** for a centralized model |
| **Realistic scale** | 100 near-blind nodes: 97.8% intact, still working (88.7%) after 90% are destroyed |
| **No synchronization** | 93.9% async vs 93.7% sync (+0.2 pts) — proven with a formal Lipschitz bound |
| **Plant-inspired coverage** | 63% coverage vs 26% for a random walk (~2.4×) |
| **Cyber-attack detection** | 100% / 93% / 99% on three attack models, from physics alone |

## Honest limits (stated, not hidden)

- **No accuracy superiority.** QMAS does not beat a classical detector in calm conditions. Its value is resilience, not raw accuracy.
- **No fault prediction.** Three predictive methods were tested; none beat a naive threshold significantly. The negative result is reported, not concealed.
- **TSAM acoustic carrier** is a concept in development with first-stage hardware evidence (a thermal-gradient effect on acoustic propagation, p < 10⁻⁹⁷). It is *observed, not yet controlled* — a usable communication channel is not yet demonstrated.

## Quick start

```bash
# requires: numpy (scipy optional)
python qmas.py                 # runs the full validation suite
python qmas.py detection       # 94.7% detection on 20 faults
python qmas.py ablation        # the 97% vs 78% resilience result
python qmas.py pgs             # plant-inspired coverage
python qmas.py async           # synchronization-free operation
python qmas.py hierarchical    # 100-node realistic scale
python qmas.py cyber           # cyber-attack detection
```

The Tennessee Eastman data files are downloaded automatically on first run. If you prefer to supply them yourself, place `d00.dat`, `d00_te.dat`, and `d01_te.dat … d21_te.dat` in a folder and set the `TEP` path at the top of `qmas.py`.

## Files

- `qmas.py` — the complete system and full validation suite (single file, numpy only)
- `TSAM_beamforming_sim.py` — directional-control simulation for the acoustic carrier (future work)
- `QMAS_final_paper.pdf` — the full paper, with all derivations, tables, and the hardware experiment

## Author

**Abdullah Hawas** — Independent Researcher, Iraq
abdullahhawas93@gmail.com

## License

Released under the MIT License — see `LICENSE`. You are free to use, modify, and build on this work; attribution is appreciated.

## Citation

If this work is useful to you:

```bibtex
@misc{hawas2026qmas,
  author = {Abdullah Hawas},
  title  = {QMAS: A Resilient, Synchronization-Free Detection Swarm
            for Critical Industrial Facilities},
  year   = {2026},
  note   = {Independent research. Code and paper:
            https://github.com/USERNAME/QMAS}
}
```
