# Self-training physical AI

A paper project: a position paper, backed by experiments, on what synthetic and real data are each
good for when training physical AI, and why an ideal physical AI model should start in simulation
and keep learning on its own observations.

Started 27 Sep 2026 from the LeRealityNet results in this repository (synthetic validation
against real performance: [`docs/sim2real.md`](../../docs/sim2real.md); the numbers used here are in
`notes/evidence.md`). The experiments in `experiments/plan.md` are meant to run on this code base.

## What we learned, in five points

1. **Simulation teaches the laws, not the system.** The laws of motion and contact transfer from
   simulation. Even an exact digital twin still leaves each installation to be identified.
2. **Self-training beats the twin on its own system, but makes a specialist.** It wins at every
   level of unmodelled complexity, then transfers worse to new installations.
3. **What makes a system particular is a few numbers.** Given an installation's five physical
   parameters, a simulation-trained model matches a model trained there with ground truth, and
   stays accurate on new installations. Identifying the numbers from observations recovers half the
   gain. On the real conveyor, they could not be identified this way.
4. **Contacts belong with the laws, their parameters with the system.** Explicit contacts, with
   parameters identified from observations, halve the contact error for spheres, not for elongated
   objects.
5. **On real cube tosses, start from simulation, then adapt.** The twin beats self-training on the
   tosses, and the twin fine-tuned on the tosses beats both. The real tosses improve the smooth
   motion between impacts, not the impacts. A more faithful twin (a tumbling cube) does not help at
   impacts.

In one line: keep the laws in simulation, and let each system identify itself where it can.

## The starting thesis, in five steps

The hypotheses the paper started from; the points above are what the experiments kept of them.

1. **Universal physics is best learned from simulation.** The rules of rigid-body motion (gravity,
   contact, friction, rolling) are well understood and cheap to simulate, one at a time, in a setup
   chosen for training: full coverage, exact labels, as much data as needed. They are universal, and
   their parameters are few.
2. **Synthetic data stops scaling with the system's complexity.** A complex system (many
   interacting parts, people in the loop, wear, unmodelled couplings) needs a digital twin. A twin
   is designed by hand, and its fidelity to the real physics drops as the system grows: every
   unmodelled interaction is a systematic error.
3. **A low-fidelity twin is worse than no twin, for training and at runtime.** It trains the
   model on the wrong dynamics, and a runtime that trusts it is confidently wrong.
4. **For the complex part, the physical system is the better teacher.** It is consistent with
   itself by construction. A model that learns from its own predict-observe-compare-correct loop,
   without labels, learns the system as it is.
5. **So an ideal physical AI model trains itself:** universal physics from simulation, the
   system's own behaviour from self-supervision on the system, and a structure that keeps the two
   apart.

## Layout

- `paper/outline.md`: the paper's structure, claim by claim, with the evidence each claim has and
  the evidence it still needs.
- `paper/main.tex`: the paper (LaTeX, natbib author-year), and `paper/main.pdf`, the last build.
  Build with `make` in `paper/` (Tectonic: `brew install tectonic`) or `make latexmk`; `make figures`
  redraws the figures from the repository's results. It also compiles as-is on Overleaf. Text still waiting on an experiment is
  marked `\pending{...}` and renders in orange.
- `paper/refs.bib`: the references, checked against publisher pages and arXiv; `% CHECK` comments
  name what is still to confirm.
- `paper/figures/`: the figures and the scripts that draw them (`fig1_schematic.py`).
- `experiments/plan.md`: the experiments the paper needs, with decision rules set in advance.
- `notes/evidence.md`: what the LeRealityNet experiments already show, with numbers.

## Status

- The experiments in `experiments/plan.md` have run (E1 to E7b, predictions fixed before each run).
  Their outcomes are in the plan and in `notes/evidence.md`; the five points above sum them up.
