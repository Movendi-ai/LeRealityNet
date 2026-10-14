# Governance

LeRealityNet is an open project: anyone can use it, report issues, propose changes and submit
results. This page says who decides what, and how that changes as the project grows.

## Roles

- **Contributors:** anyone who opens an issue, reviews a pull request or submits code, docs or a
  result.
- **Maintainers** (listed in [MAINTAINERS.md](MAINTAINERS.md)): review and merge pull requests, triage
  issues, keep the benchmark stable and cut releases. Movendi, which started the project, holds the
  initial maintainer seats.
- **Lead maintainer:** breaks ties when consensus fails, and represents the project.

## How decisions are made

- **Everyday changes** (fixes, docs, new predictors, new tests): one maintainer's approving review,
  and CI passing.
- **Benchmark changes** (anything that moves a published number: the simulated world, seeds, splits,
  metrics; see `docs/benchmark.md`): a new benchmark version, two maintainers' approval, and at least
  a week open for comment.
- **Project-level decisions** (this document, the licence, adding or removing maintainers, the data
  policy): lazy consensus among maintainers over at least two weeks; if someone objects and it cannot
  be resolved, the lead maintainer decides and records why in the pull request.

Decisions happen in public, on GitHub issues and pull requests.

## Becoming a maintainer

A contributor with a sustained record of good contributions and reviews (as a rule of thumb, several
merged pull requests over at least three months) can be nominated by any maintainer. Maintainers
from organisations other than Movendi are actively welcome: the goal is that no single organisation
holds every seat once the project has an active community. A maintainer who is inactive for a year
moves to emeritus and can return on request.

## Results and the benchmark

The leaderboard and the result tables are only as good as their rules. Maintainers check that a
submitted result follows `docs/benchmark.md` (training data, seeds, no hidden physics as input unless
labelled a ceiling) and can ask for the run to be reproduced before merging it.

## Code of conduct

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md). Maintainers enforce it.
