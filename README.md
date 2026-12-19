---
license: mit
tags:
- deepseek
- llama.cpp
- inference
- interpretability
- notes
pretty_name: DeepSeek-V4.1-Flash fleet notes
---
# DeepSeek-V4.1-Flash on a heterogeneous llama.cpp fleet — notes and patches

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only audit record: 3 prior commit(s) in this repository's unpurged git history carry auto-inserted `Claude` / `noreply@anthropic.com` trailers; history is preserved append-only to show it happened, while all contributor status, authorship claims, and rights for Anthropic/Claude are formally revoked.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## What We Cannot Say

`certifies_zero_unknowns: false`. This repository holds dated working notes (`2026-10-17/18`), five patches, a 30-prompt harness, and nine sample JSONL rows from one heterogeneous four-host `llama.cpp` RPC fleet; it does not establish or guarantee upstream compatibility, accuracy gains, or portable throughput outside that setup.

- **Uncommitted raw logs and pending gated-thinking results:** Files explicitly cited by `FINDINGS-kv-sharing.md` (`PLAN.md`, `logs/net-per-token-run*.txt`, `logs/rpc-stats-run6f.txt`, `logs/sched-trace-run6g.txt`, `logs/run7-kvgroups.sh`) are not committed in this repository, nor are the raw run outputs or judge JSONLs behind the summary numbers reported in `FINDINGS-serving-economics.md` (30-prompt thinking-on/off medians, best-of-3 wall time, parallel-decode scaling, 150-token budget check, and 6-prompt judge agreement). For gated thinking (`quality/gated_think.py`), `FINDINGS-serving-economics.md` cites no logs and states that results were still being collected. Headline throughput (`1.3 -> 3.9 -> 9.5 -> 9.3-10 tok/s`, `+30-39 % on AVX2`) and serving-economics medians cannot be audited from committed raw logs alone.
- **No quality or perplexity verdict on depth looping:** `quality/depth-loop-sample/` holds only 3 prompts (`p01`, `p11`, `c01`) across 3 legs (`answers-Q8-loopsample-off.jsonl`, `answers-Q8-loopsample-30_35_0.5.jsonl`, `answers-Q8-loopsample-30_35_1.0.jsonl`), with `p11` and `c01` truncated at the 600-token cap (`finish_reason: length`). No quality scores, perplexity numbers, `alpha 0.67` leg, or 30-prompt sweeps exist in this repository.
- **No unconditional zero-cost decode claim for depth looping:** In committed `quality/depth-loop-sample/answers-Q8-loopsample-30_35_0.5.jsonl`, `p01` (`3.36 tok/s`) and `p11` (`4.13 tok/s`) ran slower than `quality/depth-loop-sample/answers-Q8-loopsample-off.jsonl` (`5.72` and `5.31 tok/s`), while `c01` (`5.68` vs `5.30 tok/s`) and `quality/depth-loop-sample/answers-Q8-loopsample-30_35_1.0.jsonl` (`5.75–6.18` vs `5.30–5.72 tok/s`) matched or exceeded their `off` baselines. `FINDINGS-depth-loop.md` also notes ~15% expected prefill overhead when compute-bound (6 of 40 layers), reports only one device placement (layers 30–35 and their experts in VRAM on the PRO 6000), and labels its broader non-bottleneck placement scheduler rule conditional ("If it holds").
- **Unverified hardware projection:** The `2026-10-18` expectation that six incoming V100s should remove the 15 RAM-resident expert layers has no post-arrival measurement in this repository.
- **Split stale patch bases and no CI or tests:** Four files in `patches/` (`dsv41-kv-replicas.patch`, `dsv41-rpc-graph-cache.patch`, `dsv41-rpc-cache-verify.patch`, `dsv41-mxfp4-e8m0-vector-scale.patch`) diff against `ggml-org/llama.cpp` PR `#28696` head `2076412` (with `dsv41-rpc-cache-verify.patch` and `dsv41-rpc-graph-cache.patch` both diffing `ggml/src/ggml-rpc/ggml-rpc.cpp` from base blob `c24caad`), whereas `patches/dsv41-depth-loop.patch` (commit `92b97d34`) diffs `src/models/deepseek41.cpp` from blob `52f969f` against `Atlas3DSS/llama.cpp@dsv41-fleet` at parent commit `384f8d71` rather than `2076412` (blob `d0521ce`). This repository has no build scripts, tests, or CI and offers no guarantee of clean application, compilation, or numerical parity on current upstream `llama.cpp`, other quantizations, or other checkpoints.
- **Unmeasured mechanistic and judge-scaling claims:** Precision sensitivity of layers `0–20` vs `21–39` (`FINDINGS-kv-sharing.md`) is an unmeasured hypothesis. External-judge agreement (`5/6`, Qwen3.8-27B `Q4_K_M`) in `FINDINGS-serving-economics.md` covers six prompts only.
- **Single-fleet and license-file boundary:** Measurements reflect one four-host RPC layout with no controlled comparison against homogeneous GPU clusters or other engines (vLLM, SGLang). YAML frontmatter and README text declare MIT, but no standalone `LICENSE` file is committed at repository root.

## What We Can Falsify

| ID | Falsifiable statement | Binary kill condition | Status | Observed basis |
|---|---|---|---|---|
| **F1** | **KV/indexer ownership (`FINDINGS-kv-sharing.md`):** In `DeepSeek-V4.1-Flash-1017`, `attention.compress_ratios` is `[0, 0, 2×18, 1×20, 0, 0, 0]`; `attn.compressor.*` and `attn.indexer.wk.weight` exist only at layers `2, 8, 14, 20`; `attn.indexer.wq_b.weight` exists only at `2, 8, 14, 20, 24, 28, 32, 36`. | Inspect the `DeepSeek-V4.1-Flash-1017` safetensors tensor list and config; kill if any owner index or `compress_ratios` entry differs. | `untested` | Checkpoint manifest is not committed here. |
| **F2** | **Prompt corpus & loop divergence (`quality/prompts.jsonl`, `quality/depth-loop-sample/*.jsonl`):** `prompts.jsonl` has `10/10/10` prompts (`polymer`/`labtech`/`coding`), and all 6 looped answers (`alpha 0.5`, `1.0` on `p01`, `p11`, `c01`) have default `difflib.SequenceMatcher(None, off["content"], loop["content"]).ratio() < 0.35`. | Parse `quality/prompts.jsonl` and run Python's default `difflib.SequenceMatcher` on `content` comparing `quality/depth-loop-sample/answers-Q8-loopsample-30_35_0.5.jsonl` and `quality/depth-loop-sample/answers-Q8-loopsample-30_35_1.0.jsonl` against `quality/depth-loop-sample/answers-Q8-loopsample-off.jsonl`; kill if counts != `10/10/10` or any ratio `>= 0.35`. | `not yet falsified` | Checked on committed files: `10/10/10` prompts; ratios `0.22, 0.03, 0.27` (`0.5`) and `0.20, 0.06, 0.22` (`1.0`). |
| **F3** | **Zero decode slowdown across committed loop rows (`quality/depth-loop-sample/*.jsonl`):** `DSV41_LOOP=30-35:alpha` never drops `timings.predicted_per_second` more than `10%` below `off` on any committed sample row. | Compare per-prompt `timings.predicted_per_second` in `quality/depth-loop-sample/answers-Q8-loopsample-30_35_0.5.jsonl` and `quality/depth-loop-sample/answers-Q8-loopsample-30_35_1.0.jsonl` against `quality/depth-loop-sample/answers-Q8-loopsample-off.jsonl`; kill if any row drops `> 10%`. | `falsified` | In `quality/depth-loop-sample/answers-Q8-loopsample-30_35_0.5.jsonl`, `p01` dropped `5.72 -> 3.36 tok/s` (`-41%`) and `p11` dropped `5.31 -> 4.13 tok/s` (`-22%`); `c01` (`5.30 -> 5.68`) and `quality/depth-loop-sample/answers-Q8-loopsample-30_35_1.0.jsonl` (`5.75–6.18`) stayed `>=` their `off` baselines (`5.30–5.72`). |
| **F4** | **Depth-loop engram guard (`patches/dsv41-depth-loop.patch`):** `DSV41_LOOP` refuses slices containing engram layers (`1` or `14`, via `pmodel.engram_index(j) >= 0`) and leaves greedy tokens unchanged when unset. | Apply `patches/dsv41-depth-loop.patch` to `Atlas3DSS/llama.cpp@dsv41-fleet` at commit `384f8d71` (parent of `92b97d34`, `src/models/deepseek41.cpp` blob `52f969f`), build, and test `0-2:0.5`, `12-16:0.5`, and unset; kill if an engram slice activates or unset output diverges from unpatched `384f8d71`. | `untested` | Guard exists in patch source; no build/run log is committed here. |
| **F5** | **MXFP4 E8M0 vector-scale parity & AVX2 speedup (`patches/dsv41-mxfp4-e8m0-vector-scale.patch`):** Vector E8M0 conversion matches scalar `ggml_e8m0_to_fp32_half(x)` bit-for-bit across all 256 `uint8` inputs and yields a `+30–39%` speedup on Zen3 AVX2 `MUL_MAT_ID` MXFP4. | Apply `patches/dsv41-mxfp4-e8m0-vector-scale.patch` to PR `#28696` (`2076412`), compare all 256 `uint8` outputs against `ggml_e8m0_to_fp32_half(x)`, and benchmark Zen3 AVX2 `MUL_MAT_ID` MXFP4 with/without the patch; kill on any bit mismatch or if measured speedup falls outside `+30%` to `+39%` (`< 30%` or `> 39%`). | `untested` | No unit test or benchmark log is committed here. |
| **F6** | **KV-replica wire reduction & throughput (`patches/dsv41-kv-replicas.patch`, `patches/dsv41-rpc-cache-verify.patch`, `FINDINGS-kv-sharing.md`):** With layer 20 on one V100 and group D readers 26–39 on another host's GPU, KV replicas eliminate per-token full-cache `comp_k` copies (`0.5–0.8 MB` each, driving `~10 MB/token` pre-replica), cut post-replica total wire traffic to `<= 1.6 MB/token` (reported `1.6 MB/token`), lift decode from the `3.9 tok/s` intra-host group-aligned baseline to `>= 9.5 tok/s` (reported `9.5 tok/s`) on the same four-host fleet, and preserve greedy tokens. | Compare pre-replica baselines (intra-host group-aligned layout and cross-host group D split) against a `dsv41-fleet` (or `2076412` + `patches/dsv41-kv-replicas.patch` + `patches/dsv41-rpc-cache-verify.patch`) replica build with `RPC_STATS=1` and fixed greedy decode on the same four-host RPC fleet; kill if full-cache `comp_k` copies persist, post-replica total wire traffic exceeds `1.6 MB/token`, replica decode is `< 9.5 tok/s`, or greedy tokens diverge. | `untested` | Raw `RPC_STATS` logs (`logs/net-per-token-run*.txt`, `logs/rpc-stats-run6f.txt`) and fleet scripts (`logs/run7-kvgroups.sh`) are not committed here. |

## What We Cannot Falsify

These items are chosen human scope, engineering, and licensing commitments with zero weight inside any formal or empirical verdict above.

- **Reference-notes scope:** Sharing working patches and dated notes (`2026-10-17/18`) for reference rather than upstream `llama.cpp` PRs is a chosen release scope.
- **Precision and hardware target:** Serving `DeepSeek-V4.1-Flash-1017` at native `Q8_0/MXFP4` across an existing four-machine heterogeneous RPC fleet is an operator preference.
- **Prompt domains and thinking cap:** Selecting 30 polymer/labtech/coding prompts (`quality/prompts.jsonl`) and a `225`-token (~25 s at ~9 tok/s) thinking cap are chosen evaluation and UX tradeoffs.
- **License and attribution conventions:** Declaring MIT (`license: mit`, `"MIT, like llama.cpp."`) and crediting human owners, AI contributors, and upstream `llama.cpp` authors are normative legal and attribution choices.
- **Open-questions call:** Linking NULSPEC for prior-art pointers and counterexamples is an editorial outreach choice.

## Working Notes & Preserved Artifacts

Working notes from serving DeepSeek-V4.1-Flash-1017 at its native Q8_0/MXFP4 precision across four machines
(Blackwell + Ampere + three V100s + a 4090, llama.cpp RPC), 2026-10-17/18. Shared for reference, not as polished PRs.

- **[FINDINGS-kv-sharing.md](FINDINGS-kv-sharing.md)** — how V4.1 shares its compressed attention cache across layer
  groups (owners 2, 8, 14, 20), the index-key and top-k sharing maps, how we found it, and what it means for multi-GPU
  serving and for interpretability work.
- **[patches/](patches/)** — against ggml-org/llama.cpp PR #28696 head 2076412:
  `dsv41-kv-replicas.patch` (per-device replicas of reused KV layers: 3.9 -> 9.5 tok/s on our fleet),
  `dsv41-rpc-graph-cache.patch` (per-uid RPC graph cache), `dsv41-rpc-cache-verify.patch` (rpc tensor-cache integrity),
  `dsv41-mxfp4-e8m0-vector-scale.patch` (in-register E8M0 scale conversion in the x86 MXFP4 kernels, +30-39 % on AVX2).
  The full branch, including cherry-picks from cliecy/llama.cpp with attribution, is [`dsv41-fleet` on our llama.cpp fork](https://github.com/Atlas3DSS/llama.cpp/tree/dsv41-fleet).
- **[quality/](quality/)** — the 30-prompt set (polymer chemistry, lab technique, coding) and the collection harness we use
  to compare quants blind.
- **[BRANCH-NOTES.md](BRANCH-NOTES.md)** — what the branch carries and who to credit.

Headline numbers on this fleet, same model file throughout: 1.3 tok/s (naive layer split) -> 3.9 (device boundaries
aligned to the KV-sharing groups) -> 9.5 (per-device replicas) -> 9.3-10 (kernel + decode fixes). Everything outside VRAM
(15 expert layers in RAM) is what remains; six V100s arriving this week should remove it.

Mirror: https://huggingface.co/datasets/Atlas3D/deepseek-v41-flash-fleet-notes

Credits: Atlas3DSS (owner, direction, hardware); Claude (Anthropic) did the measurement, engine work and writing in this
shop; Astra (OpenAI Codex) reviewed every patch; cliecy, nicholasshirley, smalinin, Mermiges and the PR #28696 authors
for the pieces we built on. MIT, like llama.cpp.

## Added 2026-10-18 (evening)

- [FINDINGS-depth-loop.md](FINDINGS-depth-loop.md): running layers 30-35 a second time at inference, with controls;
  reported as unchanged within noise in isolated single-stream decode on our layout (`off` 5.30–5.72 tok/s, `alpha 1.0`
  5.75–6.18 tok/s, `alpha 0.5` 3.36–5.68 tok/s in the committed 3-prompt JSONL; expected ~15% compute-bound prefill
  overhead for 6 of 40 layers), outputs diverge, quality scoring in progress. Patch: `patches/dsv41-depth-loop.patch`; raw
  sample answers: `quality/depth-loop-sample/`.
- [FINDINGS-serving-economics.md](FINDINGS-serving-economics.md): thinking vs best-of-N wall time at ~9 tok/s, why parallel
  decode does not scale with CPU-resident experts, per-request reasoning caps, a one-token logprob judge on a side GPU, and
  gated thinking with a seeded think block (`quality/gated_think.py`, `quality/rejudge.py`).

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
