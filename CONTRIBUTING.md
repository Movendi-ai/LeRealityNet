# Contributing

LeRealityNet is meant to be small enough to read in an afternoon (sorry - not a morning person) and to run on a laptop. Contributions
that keep it that way are very welcome: new predictors, new benchmark tasks, better baselines,
bug reports, clearer docs.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[test,viz]"
pytest -q            # must pass
ruff check lrn tests examples scripts
```

## Ground rules

- **Numbers come from harnesses.** Every number in a doc names the command that printed it.
  `docs/results*.md` and `results/*.json` are generated; never edit them by hand. The tests rebuild
  the published tables from `results/*.json` and fail if one differs. Two analyses are written from a
  results file rather than generated, and say so at the top: `docs/results_e1d.md` and
  `docs/results_contact_split.md`; `docs/results_attend.md` predates its harness's current header
  (rerun `python -m lrn.attend --publish` to regenerate it).
- **Keep it CPU-friendly.** A full training run should stay under about two hours on a laptop CPU,
  and each benchmark under a minute.
- **Keep the benchmark stable.** A change that moves a benchmark number (the world, the seeds, the
  metrics) needs a new benchmark version in `docs/benchmark.md` and a note in the pull request.
- **Tests.** A bug fix comes with a regression test. `tests/` has examples: the belt-end teleport,
  and the frozen sigma head.

## Submitting a result

Open a pull request that adds your predictor (or a link to it) and the regenerated
`results/*.json` and `docs/results*.md`. Follow the rules in `docs/benchmark.md`: no hidden
physics as input unless the row is labelled as a ceiling; train on the train split only; 3 seeds.

## License

Contributions are licensed under the project's [Apache License 2.0](LICENSE): what you submit is
under the same licence, including its patent grant (section 5).

Thanks!
