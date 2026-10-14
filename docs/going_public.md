# Going public: decisions and launch steps

*Working document for the `open-source-prep` branch. Delete it in the launch commit.*

The branch holds everything that can be prepared without a decision: governance, contribution rules,
neutral URLs, the paper split and the README's community and data sections. The licence (Apache-2.0),
the lint fixes and the scrub of local paths are already on `main`. What is left is below: first the
decisions, then the launch itself.

## Decisions (Movendi)

1. **Licence: decided.** Apache-2.0, already on `main`.
2. **The organisation's name.** The branch uses `lerealitynet` (github.com/lerealitynet/LeRealityNet).
   Check it is free and register it; change the three URLs (README, CITATION.cff, pyproject.toml)
   if another name is chosen.
3. **Maintainers and contacts.** Fill in MAINTAINERS.md, CODEOWNERS (GitHub handles or a team) and
   the conduct and security contact addresses (CODE_OF_CONDUCT.md, SECURITY.md); a shared address
   that is not one person's inbox is best.
4. **The real data.** Choose one, then update README's "Data" section:
   - **as is:** the format is public, the takes stay private, the real-take results are reported;
   - **a released sample:** a few dozen takes under a data licence (CC BY 4.0, or a non-commercial
     one), giving outside labs a real benchmark;
   - **a privately scored leaderboard:** contributors submit models, Movendi scores them on held-out
     takes that never leave it.
5. **The real-take media in the README.** `docs/img/real_take.gif`, `docs/img/real_take_tracks.mp4`
   and the README's video show Movendi's rig. Keep them (with Movendi's consent) or replace them with
   simulated scenes.
6. **The paper and the git history.** The paper is removed from the branch, but **every past commit
   still contains it** (drafts, figures, notes), and the pre-registrations in
   `docs/preregistration.md` describe its thesis. If the paper must stay unpublished until it is
   submitted, publish the repository with a fresh history (one initial commit of the launch tree; the
   private repository keeps the full history) or rewrite it to remove `papers/`
   (`git filter-repo --path papers --invert-paths`). Otherwise publish the history as it is. The
   history was checked for secrets, hostnames and credentials: none.
7. **The paper's own repository.** Create it (private), and move `papers/` there from `main` with its
   history (`git filter-repo --path papers`) **before** this branch is merged, so the paper's work
   continues uninterrupted.
8. **Commit identity.** Past commits use luc@movendi.ai. Keep it (it is accurate) or use another
   address for future commits.

## Launch steps (after the decisions)

1. Apply the decisions on this branch; rebase it on `main`; run `pytest -q` and
   `ruff check lrn tests examples`.
2. Check that no fine-tuned real-take model is tracked (`git ls-files checkpoints`: simulation-trained
   checkpoints only; `out/` is ignored).
3. Merge into `main` (after step 7 above).
4. Create the organisation; transfer the repository to it (Settings, Danger Zone, Transfer); the old
   Movendi-ai URL redirects.
5. Settings: branch protection on `main` (required review, CI and DCO checks, CODEOWNERS), private
   vulnerability reporting on, Discussions on if wanted.
6. Re-enable the workflows (`gh workflow enable ci`, `gh workflow enable dco`), push, check both pass.
7. Check that the README's video (a GitHub user-attachments link uploaded while the repository was
   private) plays when logged out; re-upload it if not.
8. Make the repository public. Tag the release (0.4.0), and optionally publish to PyPI. Before
   PyPI: the wheel holds the `lrn` package only, not `checkpoints/`, so an installed package has no
   shipped models; ship them as package data or download them on first use (sdist and wheel already
   build, and `twine check` passes).
9. Delete this file.
