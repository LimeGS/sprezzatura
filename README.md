# Original Git history for the private phase branches

[Browse the integrated source](https://github.com/LimeGS/sprezzatura/tree/migration/p05-recovery) · [Review the pull requests](https://github.com/LimeGS/sprezzatura/pulls)

This branch contains the remaining Git objects for the 17 published phase tips. Keep it separate from product code. The GitHub API assigned new commit IDs to the review branches. The local source verifier also needs the exact original import commit. The pack restores all 153 original commits reachable from those phase tips, including the 152 commits on the recovery branch. The extra commit belongs to the separate Studio contract experiment.

## Restore once in a full clone

Use a fresh clone with every remote branch available. Shallow, single-branch and filtered clones can lack the shared objects. These commands create local branches under `original/`. They do not write to GitHub or move existing branches.

```bash
git clone --branch migration/p05-recovery https://github.com/LimeGS/sprezzatura.git
cd sprezzatura
(
  set -euo pipefail
  archive=origin/archive/original-history
  test "$(git rev-parse "$archive:history.pack")" = 71149ad0d734936fa809869a6f9968f2019bfad3
  test "$(git rev-parse "$archive:restore-refs.txt")" = 7da3486ab0d076d03265025198a65c024b4e51dc
  git show "$archive:history.pack" | git index-pack --strict --stdin
  git show "$archive:restore-refs.txt" | git update-ref --stdin
  test "$(git rev-parse original/p05-recovery)" = fa5d548474da6e600867a3dcdff330af4ed6f211
  test "$(git rev-parse original/p02)" = 6413a51647ddc15fd644cb1b91fb347265f32d90
  git diff --exit-code original/p05-recovery origin/migration/p05-recovery
  git fsck --full --no-dangling
)
```

The two recovery tips share tree `1785bea370b0eec40f33af47981d13223e053b21`. Stay on the review branch to work with the GitHub PRs. To inspect the original local revision, run `git switch --detach original/p05-recovery`. Follow the source README and run `make check-fast` with the documented prerequisites.

The supplemental pack depends on the published phase trees. It contains 153 commit objects, 555 trees and 176 historical file versions. Its SHA-256 is `b6ddd4bfcd9210ae0f34b3b52691460f0249db3218c089aa2c1711ab4f3553c1`. The ref list uses only Git's create operation and will refuse to overwrite existing branches.
