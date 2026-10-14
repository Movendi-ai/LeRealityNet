# Security

LeRealityNet is research code that runs locally. Two things are still worth reporting privately:

- **Loading untrusted files.** Checkpoints are PyTorch files and recorded takes are directories of
  arrays; a crafted file could exploit the loaders. Only load checkpoints and takes you trust.
- **Anything in the repository that should not be public** (credentials, personal data).

Report either through GitHub's private vulnerability reporting (the repository's Security tab) or to
**TODO: security contact address**, not in a public issue. A maintainer will acknowledge it within a
week.
