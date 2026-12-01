# Worktree Disk-Pressure Optimization Runbook (`P15` / `P15b`)

This runbook documents the 3-tier worktree disk-pressure reduction suite on `/dev/md127` (`/mnt/raid0/llm`, `ext4`, `3.7 TiB` total):

1. **Tier 1 (`P15` / `PM-WORKTREE-DISK-RECLAIM-1`)**: Zero-data-loss audit and safe reclamation of verified clean+merged linked worktrees and stale git-ignored `build*` caches.
2. **Tier 2 (`P15b-sparse`)**: Immediate zero-root cone-mode `git sparse-checkout` helper (`create_lean_worktree.py`) that excludes `artifacts/` (`1,069.0 MiB` tracked / `1,139 MiB` on disk) by default for `75–93%` smaller worktrees on `ext4`.
3. **Tier 3A (`P15b-xfs-cow`)**: One-time root setup of a sparse XFS `reflink=1` loopback image at `/mnt/raid0/llm/worktrees-xfs.img` mounted at `/mnt/raid0/llm/worktrees-cow`, placing **both** seed clones and linked worktrees on the same XFS mount so `FICLONE` avoids `EOPNOTSUPP` (no `ext4` reflink) and `EXDEV` (cross-FS clone) for `89–96%` CoW deduplication.

---

## 1. Tier 1 Live Reclamation Summary (`/dev/md127`)

Executed `2026-12-01` under strict Zero-Data-Loss rules (zero `--force`, zero `git worktree prune`, zero `git gc`, zero `-D` branch deletes, zero edits to protected/active/recent/dirty/unmerged/locked trees).

| Metric | Pre-Cleanup | Post-Cleanup | Delta |
| --- | --- | --- | --- |
| `df -h /mnt/raid0/llm` | `3.7T` / `3.3T` used / `213G` avail (`95%`) | `3.7T` / `3.3T` used / `236G` avail (`94%`) | `+23G` avail (`-1%` Use%) |
| `df -B1` Used bytes | `3,598,391,431,168` | `3,572,831,096,832` | `-25,560,334,336 B` (`23.80 GiB` net) |
| `df -B1` Available bytes | `227,841,388,544` | `253,401,722,880` | `+25,560,334,336 B` |
| `/mnt/raid0/llm/worktrees` | `156,030 MiB` (`152.37 GiB`) | `140,822 MiB` (`137.52 GiB`) | `-15,208 MiB` (`14.85 GiB`) |
| `/workspace/.worktrees` | `34,443 MiB` (`33.64 GiB`) | `33,227 MiB` (`32.45 GiB`) | `-1,216 MiB` (`1.19 GiB`) |

### What Was Removed Safely

- **11 verified clean+merged linked worktrees** (`9,453 MiB` / `9.23 GiB`) via `git worktree remove <path>` (no `--force`), plus **7** merged local branches via `git branch -d`:
  - `/mnt/raid0/llm/worktrees/mains/autokernel-unified-research-20260908` (`3,922 MiB`)
  - `/mnt/raid0/llm/epyc-root/.worktrees/ak-c22-ratifier-20261126` (`1,216 MiB`)
  - `/mnt/raid0/llm/tmp/wt-job2-20261123` (`1,210 MiB`)
  - `/mnt/raid0/llm/worktrees/mains/handoff-df2-20261101` (`1,002 MiB`)
  - `/mnt/raid0/llm/worktrees/pm-rehearsal` (`325 MiB`)
  - `/mnt/raid0/llm/worktrees/pm-stoppark-deploy` (`323 MiB`)
  - `/mnt/raid0/llm/worktrees/mains/h-h2` (`313 MiB`)
  - `/mnt/raid0/llm/worktrees/orch-codemode-rel` (`311 MiB`)
  - `/mnt/raid0/llm/epyc-orchestrator/.worktrees/ak-tocspec-20261121` (`298 MiB`)
  - `/mnt/raid0/llm/tmp/delegation-context-preassembly/cf3c-binding/source` (`296 MiB`)
  - `/mnt/raid0/llm/worktrees/mains/previous_work_wrapup` (`237 MiB`)
- **24 stale git-ignored `build*` caches** (`15,429 MiB` / `15.07 GiB`) inside non-protected, unlocked `llama.cpp` worktrees/trees (`>7.8` days old, verified `git check-ignore`, not in `/mnt/raid0/llm/kernels/`, unused by any live `/proc/*/cwd` or `/proc/*/maps`), preserving all source files and commits. (1 additional build dir `/mnt/raid0/llm/llama.cpp-dflash/build`, `217 MiB`, was skipped due to `uid 1001` ownership.)
- **Total measured items reclaimed**: `24,882 MiB` (`24.30 GiB`), `0` force-removals, `0` unmerged commits lost.

### Why `>=100 GiB` / `<=90%` Requires Operator Review Beyond Safe Worktree Cleanup

- Out of `395` unique audited worktree/directory entries (`244.07 GiB` pre-cleanup), `384` entries (`227.87 GiB` pre-cleanup / `212.80 GiB` after build-cache cleanup) are **dirty** (`108` worktrees = `114.52 GiB`), **unmerged** (`93` worktrees = `54.04 GiB`), **locked** (`38` worktrees = `25.57 GiB`), **unregistered** (`121` dirs = `33.74 GiB`), **protected** (`18` = `6.81 GiB`), or **recent `<24h`** (`1` = `0.17 GiB`).
- Outside `/mnt/raid0/llm/worktrees`, major RAID0 consumers observed are `/mnt/raid0/llm/tmp` (`570,474 MiB` / `557.10 GiB`), `/mnt/raid0/llm/cache` (`63,462 MiB` / `61.97 GiB`), and `/mnt/raid0/llm/.trash` (`25,436 MiB` / `24.84 GiB`).

Full machine-readable receipt: `data/c26-campaign-20261130/PM-WORKTREE-DISK-RECLAIM-1.json`.

---

## 2. Tier 2: Immediate Zero-Root Sparse Checkout (`ext4`)

Use `/workspace/repos/epyc-inference-research/scripts/utils/create_lean_worktree.py` for all new `epyc-root` worktrees. It runs `git worktree add --no-checkout`, enables `extensions.worktreeConfig`, initializes `git sparse-checkout init --cone`, and checks out every top-level directory **except `artifacts/`** by default.

```bash
# Preview commands without touching disk
python3 /workspace/repos/epyc-inference-research/scripts/utils/create_lean_worktree.py \
  --repo /workspace \
  --branch feat/my-task \
  --path /mnt/raid0/llm/worktrees/my-lean-wt \
  --dry-run

# Create a lean worktree (~100-350 MiB instead of 1.39 GiB)
python3 /workspace/repos/epyc-inference-research/scripts/utils/create_lean_worktree.py \
  --repo /workspace \
  --branch feat/my-task \
  --path /mnt/raid0/llm/worktrees/my-lean-wt

# Opt in to artifacts/ when a task genuinely needs them
python3 /workspace/repos/epyc-inference-research/scripts/utils/create_lean_worktree.py \
  --repo /workspace \
  --branch feat/my-artifact-task \
  --path /mnt/raid0/llm/worktrees/my-full-wt \
  --include-artifacts
```

---

## 3. Tier 3A: Same-FS XFS `reflink=1` on a Sparse Loopback Image + `git-coworktree` (One-Time Root Setup)

Because `/dev/md127` is `ext4`, `FICLONE` fails with `EOPNOTSUPP`. Placing a **sparse loopback XFS image** (`reflink=1`) at `/mnt/raid0/llm/worktrees-xfs.img` and mounting it at `/mnt/raid0/llm/worktrees-cow` gives `89–96%` CoW deduplication **without repartitioning `/dev/md127`**. Both the **seed clone** (`seeds/`) and **linked worktrees** (`worktrees/`) **must reside inside `/mnt/raid0/llm/worktrees-cow`** so `FICLONE` never hits `EXDEV`.

### 3.1 One-Time Host Root Setup & Container Mount Sequence (Copy-Paste)

> **Container bind-propagation note (verified on `epyc-root`):** On the host, `/mnt/raid0` (`/dev/md127`, `ext4`) is `shared:124` and `/mnt/raid0/llm` is a subdirectory (not a mountpoint), while Docker mounts `/mnt/raid0/llm -> /mnt/raid0/llm` into the `epyc-root` container with `prop=rprivate`. Therefore:
> 1. **Activate the host XFS loop mount FIRST** (Steps 1–5 below). Do **not** bind an empty directory before the XFS mount is active, and do not rely on `docker restart` (propagation is fixed at container creation).
> 2. **Add the dedicated child bind** to `/mnt/raid0/llm/epyc-root/.devcontainer/devcontainer.json` (`mounts` array):
>    ```json
>    "source=/mnt/raid0/llm,target=/mnt/raid0/llm,type=bind",
>    "source=/mnt/raid0/llm/worktrees-cow,target=/mnt/raid0/llm/worktrees-cow,type=bind",
>    ```
>    *(Tighter and preferred over changing `/mnt/raid0/llm` to `bind-propagation=rshared`.)*
> 3. **Recreate the `epyc-root` container** (at a clean checkpoint when no live GPU/CPU jobs are running) and verify `FSTYPE=xfs` inside the container via `findmnt -T`.

```bash
# 0. Verify host filesystem & propagation (-T queries the containing mountpoint)
findmnt -T /mnt/raid0/llm -o TARGET,SOURCE,FSTYPE,PROPAGATION

# 1. Install XFS tools (git-coworktree v0.1.0 is already at /mnt/raid0/llm/tools/bin;
#    alternative: go install go.dw1.io/git-coworktree@latest)
sudo apt-get update && sudo apt-get install -y xfsprogs

# 2. Create a sparse 200 GiB backing file on /mnt/raid0/llm (uses ~0 B until written)
sudo truncate -s 200G /mnt/raid0/llm/worktrees-xfs.img

# 3. Format with XFS reflink=1 and CRC metadata
sudo mkfs.xfs -m reflink=1,crc=1 /mnt/raid0/llm/worktrees-xfs.img

# 4. Mount with loop,noatime and hand ownership to uid/gid 1000:1000 (node:node)
sudo mkdir -p /mnt/raid0/llm/worktrees-cow
sudo mount -o loop,noatime /mnt/raid0/llm/worktrees-xfs.img /mnt/raid0/llm/worktrees-cow
sudo chown -R 1000:1000 /mnt/raid0/llm/worktrees-cow

# 5. Persist across reboots (/etc/fstab or systemd mount unit below), then add the dedicated
#    child bind in .devcontainer/devcontainer.json and RECREATE the epyc-root container.
# 6. Verify XFS visibility inside the recreated container:
#    docker exec epyc-root findmnt -T /mnt/raid0/llm/worktrees-cow -o TARGET,SOURCE,FSTYPE,PROPAGATION
#    # expect FSTYPE=xfs
```

### 3.2 Persist Across Reboots (`/etc/fstab` or `systemd` Mount Unit)

Option A — `/etc/fstab`:

```bash
echo '/mnt/raid0/llm/worktrees-xfs.img  /mnt/raid0/llm/worktrees-cow  xfs  loop,noatime,nofail,x-systemd.requires-mounts-for=/mnt/raid0/llm  0  0' | sudo tee -a /etc/fstab
sudo systemctl daemon-reload
```

Option B — `systemd` unit (`/etc/systemd/system/mnt-raid0-llm-worktrees\x2dcow.mount`):

```ini
[Unit]
Description=Sparse XFS reflink=1 CoW Worktree Pool
After=mnt-raid0-llm.mount

[Mount]
What=/mnt/raid0/llm/worktrees-xfs.img
Where=/mnt/raid0/llm/worktrees-cow
Type=xfs
Options=loop,noatime

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now 'mnt-raid0-llm-worktrees\x2dcow.mount'
```

### 3.3 Seed Placement, `git-coworktree`, and Verification

```bash
# Verify reflink=1 is active
xfs_info /mnt/raid0/llm/worktrees-cow | grep -E "reflink=1|ftype=1"

# Verify FICLONE + shared extents with cp --reflink=always and filefrag
mkdir -p /mnt/raid0/llm/worktrees-cow/.probe
dd if=/dev/urandom of=/mnt/raid0/llm/worktrees-cow/.probe/a.bin bs=1M count=4 status=none
cp --reflink=always /mnt/raid0/llm/worktrees-cow/.probe/a.bin /mnt/raid0/llm/worktrees-cow/.probe/b.bin
/usr/sbin/filefrag -v /mnt/raid0/llm/worktrees-cow/.probe/a.bin /mnt/raid0/llm/worktrees-cow/.probe/b.bin
rm -rf /mnt/raid0/llm/worktrees-cow/.probe

# Place BOTH seed clone and worktrees inside /mnt/raid0/llm/worktrees-cow
mkdir -p /mnt/raid0/llm/worktrees-cow/seeds /mnt/raid0/llm/worktrees-cow/worktrees
git clone /workspace /mnt/raid0/llm/worktrees-cow/seeds/epyc-root

# git-coworktree v0.1.0 is installed at /mnt/raid0/llm/tools/bin/git-coworktree.
# The helper below prepends that directory to PATH; the devcontainer PATH includes it too.
# Tier 3A CoW: full checkout (same-FS seed and target). A new branch starts from the
# seed's HEAD; an existing non-checked-out branch is available as origin/<branch>.
git -C /mnt/raid0/llm/worktrees-cow/seeds/epyc-root coworktree add \
  -b feat/cow-demo /mnt/raid0/llm/worktrees-cow/worktrees/cow-demo HEAD

# Or let create_lean_worktree.py do it (CoW requires --include-artifacts; see note):
python3 /workspace/repos/epyc-inference-research/scripts/utils/create_lean_worktree.py \
  --repo /workspace \
  --branch feat/cow-demo \
  --path my-cow-wt \
  --cow-xfs-root /mnt/raid0/llm/worktrees-cow \
  --include-artifacts

# Tier 2 sparse-only (NO CoW): omit --include-artifacts (or omit --cow-xfs-root).
# git-coworktree makes no clones when sparse checkout is active, so Tier 2 + Tier 3A
# cannot be combined; the helper prints a WARNING and drops CoW in that case.
```

---

## 4. `retained_for_operator_review` (Top 25 Largest Skipped Entries)

All items below were **kept intact** by Zero-Data-Loss rules. Sizes reflect post-build-cache cleanup (`MiB`).

| Path | Size (`MiB`) | Disposition | Reason(s) Retained |
| --- | ---: | --- | --- |
| `/mnt/raid0/llm/worktrees/mains/autokernel-v27-integration-20260821` | 5703 | `SKIP_UNMERGED` | unmerged_commits (dirty=0, unmerged=49) |
| `/mnt/raid0/llm/worktrees/acceptance` | 4226 | `SKIP_UNREGISTERED` | not_a_registered_worktree (dirty=0, unmerged=0) |
| `/mnt/raid0/llm/llama.cpp-experimental` | 3609 | `SKIP_DIRTY` | dirty_status (dirty=4, unmerged=0) |
| `/mnt/raid0/llm/worktrees/mains/akx-p2c-live-ordering-20260915` | 3186 | `SKIP_DIRTY` | dirty_status (dirty=2, unmerged=0) |
| `/mnt/raid0/llm/worktrees/f2-aksurf` | 2148 | `SKIP_UNMERGED` | unmerged_commits (dirty=0, unmerged=1) |
| `/mnt/raid0/llm/epyc-inference-research/.worktrees/ak-seeds-aku-prep-20261124` | 2147 | `SKIP_DIRTY` | dirty_status (dirty=10, unmerged=0) |
| `/mnt/raid0/llm/worktrees/pm-dedup-research` | 2132 | `SKIP_UNMERGED` | unmerged_commits (dirty=0, unmerged=1) |
| `/mnt/raid0/llm/worktrees/rtg57-fa4b-accounting-20261102` | 2119 | `SKIP_LOCKED` | locked, dirty_status (dirty=9, unmerged=0) |
| `/mnt/raid0/llm/epyc-inference-research/.worktrees/ak-recipe-served-r2-20261124` | 2112 | `SKIP_DIRTY` | dirty_status (dirty=2, unmerged=0) |
| `/mnt/raid0/llm/epyc-inference-research/.worktrees/canon-official-sampling-20261124` | 2111 | `SKIP_DIRTY` | dirty_status (dirty=6, unmerged=0) |
| `/mnt/raid0/llm/epyc-inference-research/.worktrees/ak-journal2-20261121` | 2109 | `SKIP_DIRTY` | dirty_status (dirty=4, unmerged=0) |
| `/mnt/raid0/llm/epyc-inference-research/.worktrees/ak-lb11-s2-20261122` | 2109 | `SKIP_DIRTY` | dirty_status (dirty=1, unmerged=0) |
| `/mnt/raid0/llm/epyc-inference-research/.worktrees/ak-profile-unit-20261122` | 2109 | `SKIP_DIRTY` | dirty_status (dirty=1, unmerged=0) |
| `/mnt/raid0/llm/tmp/codex-v11-campaign-matrix-20261128` | 2109 | `SKIP_DIRTY` | dirty_status (dirty=1, unmerged=0) |
| `/mnt/raid0/llm/worktrees/bwcensus-served-20261125` | 2108 | `SKIP_DIRTY` | dirty_status (dirty=1, unmerged=0) |
| `/mnt/raid0/llm/worktrees/cx10-attempt-digest` | 2107 | `SKIP_UNMERGED` | unmerged_commits (dirty=0, unmerged=1) |
| `/mnt/raid0/llm/worktrees/cx10-lesson` | 2107 | `SKIP_UNMERGED` | unmerged_commits (dirty=0, unmerged=1) |
| `/mnt/raid0/llm/worktrees/cx10-plateau` | 2107 | `SKIP_UNMERGED` | unmerged_commits (dirty=0, unmerged=1) |
| `/mnt/raid0/llm/worktrees/cx10-roofline` | 2107 | `SKIP_UNMERGED` | unmerged_commits (dirty=0, unmerged=1) |
| `/mnt/raid0/llm/worktrees/cx8-research-20261124` | 2107 | `SKIP_UNMERGED` | unmerged_commits (dirty=0, unmerged=1) |
| `/mnt/raid0/llm/tmp/wt-research-seed25-20261124` | 2107 | `SKIP_DIRTY` | dirty_status (dirty=9, unmerged=0) |
| `/mnt/raid0/llm/epyc-inference-research/.worktrees/sc-official-sampling-20261124` | 2106 | `SKIP_DIRTY` | dirty_status (dirty=1, unmerged=0) |
| `/mnt/raid0/llm/epyc-inference-research/.worktrees/ak-autotune-cfg-20261122` | 2105 | `SKIP_DIRTY` | dirty_status (dirty=1, unmerged=0) |
| `/mnt/raid0/llm/worktrees/rtg57-kvu126-matrix-20261102` | 2057 | `SKIP_LOCKED` | locked (dirty=0, unmerged=0) |
| `/mnt/raid0/llm/worktrees/codex-oab30-gpu-fixture` | 2048 | `SKIP_UNREGISTERED` | not_a_registered_worktree (dirty=1, unmerged=0) |

### Additional High-Yield Targets Outside Worktrees (Operator Approval Needed)

- `/mnt/raid0/llm/tmp`: `570,474 MiB` (`557.10 GiB`)
- `/mnt/raid0/llm/cache`: `63,462 MiB` (`61.97 GiB`)
- `/mnt/raid0/llm/.trash`: `25,436 MiB` (`24.84 GiB`)
- `/mnt/raid0/llm/worktrees/mains` remaining `38` subdirectories (`~28.5 GiB` across unmerged/dirty/locked/unregistered entries such as `autokernel-v27-integration-20260821`, `akx-p2c-live-ordering-20260915`, `aku-*-accept.*`).
