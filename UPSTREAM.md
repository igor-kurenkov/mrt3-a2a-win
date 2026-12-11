# Upstream watch

This project vendors and patches the PyTorch port of Magenta RealTime 3. This
file records what the upstream sources looked like at each check, so that any
later divergence can be traced to a specific change.

## Sources

| Source | Role | Pinned at |
|---|---|---|
| `magenta-community/magenta-realtime-3` (HF model repo) | Vendored code (`code/mrt3_torch/`), weights | `1261f15eb4b46d3caaa0a384491c6166d1d10126` (2026-12-08) |
| `multimodalart/magenta-realtime-torch` (GitHub) | Same code, upstream of the HF repo | `a67c9901` (2026-12-08) |
| `magenta/magenta-realtime` (GitHub) | JAX/MLX reference implementation, model card, docs | `2adbefaa` (2026-12-10) |
| `magenta-community/magenta-rt3` (HF Space) | Reference web demo | `0996af4c38` (2026-12-08) |

## Check 2026-12-11

Verdict: **nothing material changed since this project was built.** No action
required.

- HF model repo: 3 commits, all 2026-12-08 (`initial commit`, `MRT3 PyTorch
  weights, code and model card`, `Update Space link`). No commits after that.
- Vendored code: all 6 files in `code/mrt3_torch/` are byte-identical to the
  HF `mrt3_torch/` tree (git blob hashes compared, 0 differences).
- Weights: `mrt3_base.safetensors` 4,613,080,268 bytes and
  `spectrostream.safetensors` 246,867,968 bytes — exact match with the HF LFS
  entries.
- Reference implementation: one commit after the v3.0.0 tag, `2adbefaa`
  (2026-12-10), `examples: expand ~ in Max/Pd/SC external paths; document v3
  data folder`. Touches only the Max/Pd/SuperCollider C++ externals
  (`examples/`), not the Python/MLX engine, weights, tokenizer or streaming
  contract.
- v3.0.0 itself (tag `adac8156`, 2026-12-08) is the release this project is
  based on. The recommended A2A settings quoted in its changelog
  (temperature 1.0, top-k 30, guidance 1.4 / 0.6 / 3.6) are exactly the
  defaults in `code/mrt3_torch/engine.py` used here.

## Re-checking

```powershell
# code drift
$t = Invoke-RestMethod -Headers @{ 'User-Agent'='opencode' } `
  -Uri 'https://huggingface.co/api/models/magenta-community/magenta-realtime-3/tree/main/mrt3_torch'
foreach ($e in $t) { "{0}  {1}" -f $e.oid.Substring(0,8), $e.path }

# repo-level history
Invoke-RestMethod -Headers @{ 'User-Agent'='opencode' } `
  -Uri 'https://huggingface.co/api/models/magenta-community/magenta-realtime-3/commits/main' |
  ForEach-Object { "{0}  {1}  {2}" -f $_.date, $_.id.Substring(0,10), $_.title }

# reference implementation
Invoke-RestMethod -Headers @{ 'User-Agent'='opencode' } `
  -Uri 'https://api.github.com/repos/magenta/magenta-realtime/commits?per_page=5' |
  ForEach-Object { "{0}  {1}  {2}" -f $_.commit.author.date, $_.sha.Substring(0,8), ($_.commit.message -split "`n")[0] }
```
