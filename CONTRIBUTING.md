# Contributing

LeRealityNet is meant to be small enough to read in an afternoon (sorry - not a morning person) and to run on a laptop. Contributions
that keep it that way are very welcome: new predictors, new benchmark tasks, better baselines,
bug reports, clearer docs.

LeRealityNet is open to everyone. Movendi started it and maintains it with contributors from other
organisations; how decisions are made and how to become a maintainer is in
[GOVERNANCE.md](GOVERNANCE.md). Everyone follows the [Code of Conduct](CODE_OF_CONDUCT.md).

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
  `docs/results_contact_split.md`.
- **Keep it CPU-friendly.** A full training run should stay within a few hours on a laptop CPU (v3:
  3.4 h), and each benchmark under a minute.
- **Keep the benchmark stable.** A change that moves a benchmark number (the world, the seeds, the
  metrics) needs a new benchmark version in `docs/benchmark.md` and a note in the pull request.
- **Tests.** A bug fix comes with a regression test. `tests/` has examples: the belt-end teleport,
  and the frozen sigma head.

## Signing off your commits (DCO)

Every commit must carry a `Signed-off-by:` line, certifying the
[Developer Certificate of Origin](https://developercertificate.org/): that you wrote the change, or
otherwise have the right to submit it under the project's licence. Add it with:

```bash
git commit -s -m "..."
git rebase --signoff main       # to sign off commits you already made
```

A check on every pull request fails if a commit is not signed off. There is no separate contributor
agreement: you keep the copyright on your contributions.

## Pull requests

Open an issue first for anything larger than a fix, so the approach can be agreed before the work.
A maintainer reviews every pull request; changes that move a benchmark number need two (see
GOVERNANCE.md).

## Submitting a result

Open a pull request that adds your predictor (or a link to it) and the regenerated
`results/*.json` and `docs/results*.md`. Follow the rules in `docs/benchmark.md`: no hidden
physics as input unless the row is labelled as a ceiling; train on the train split only; 3 seeds.

## License

Contributions are licensed under the project's [Apache License 2.0](LICENSE): what you submit is
under the same licence, including its patent grant (section 5).

Thanks!
