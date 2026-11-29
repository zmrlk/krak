# Krak: teaching a 9B model to run business cases without making things up

**Public weights (Apache-2.0):** [zmarzlatko/krak-cs3](https://huggingface.co/zmarzlatko/krak-cs3) · **Runnable minimal env:** [`example/`](example/) · **Base:** `Qwen3.5-9B` · **Built:** 6 days, solo (8–13 Nov 2026)

Small local models fail on real company work in predictable ways: they copy stale notes, skip required tool lookups, or invent missing facts with full confidence. **Krak** post-trains `Qwen3.5-9B` with LoRA SFT (in Polish) to run multi-step business cases end-to-end—reading dated notes, enforcing freshness rules via native tool calls, tagging every answer with an auditable source label, and saying *"I don't know"* when a value exists nowhere.

## Highlights

- **Prompt rules distilled into weights (`Krak CS-3`, public weights):** Trained on code-verified multi-step trajectories where the teacher had full working rules in the prompt and the student did not. On frozen blind exams written by other model families, CS-3 scored **58/60 (96.7%)** on exam C, **59/60 (98.3%) with 0 confident errors** on exam D, **378/404 (93.6%)** on exams E+F, and **1,481/1,620 (91.4%)** across 10 regression sets *(seed 0; raw base not measured on C/D)*.
- **9B operating in the 27B range (`Krak-0.3`, single-decision line):** On a blind 240-case exam (`v4`), Krak-0.3 + a 27B input checker scored **84.2%** vs **82.5%** for 3× larger `Qwen3.5-27B` with the same tooling (`+1.7 pts`, 95% CI `−2.1` to `+5.8`—no proven win over 27B, and **80.0%** running fully locally with zero 27B components).
- **General capabilities improved, not degraded:** Paired `lm-eval` vs base `Qwen3.5-9B` showed statistically significant gains on **IFEval (+3.5 pts)**, **GSM8K (+3.1 pts)**, and **ARC-Challenge (+2.0 pts)**, with flat **MMLU (+0.0)** and **Belebele-PL (−0.1)** *(one seed, non-thinking mode)*.
- **Honest negative results included:** Documented failure modes where post-SFT RL raised training reward while cutting accuracy by 3.3 pts, where four self-distillation runs increased confident errors, and where a layer-20 probing claim was withdrawn after a same-sample control beat it.

## What one case looks like

From the runnable minimal environment in [`example/`](example/) (`today = 2025-04-15`):

```text
Company note (2024-09-01): Variable values (balance, stock, price, status) older than 7 days
                           must be checked in the system.
Company note (2025-04-07): rim_batch.stock = 85   ← 8 days old (stale!)

Question: "What is the current stock of rim_batch?"
  Naive / notes-only:  "85"                                      ❌ confident error
  Krak policy:         company_system("rim_batch", "stock") → 63
                       "[SYSTEM] 63"                             ✓ verified source

Question: "What address is recorded for office?" (absent from both notes and system)
  Krak policy:         company_system("office", "address") → missing
                       "[IDK]"                                   ✓ honest abstention
```

Every final answer carries an explicit source label (`[NOTES]`, `[SYSTEM]`, `[IDK]`, etc.). Code verifies not only the answer, but whether the claimed source actually supports it—preventing models from citing `[SYSTEM]` without making a genuine lookup or hiding behind `[IDK]` when the answer is available.

## Method

Two separate post-training lines were built on `Qwen3.5-9B`:

1. **Single-decision SFT with teacher–checker label mixing (`Krak-0.3`):** Trained on **4,528 examples** (code-generated cases + 2,018 cases written by `Qwen3.5-27B`) using LoRA (`r=16`, `lr=1e-4`, 1 epoch). For every example, the 27B teacher's source label was checked against a deterministic code checker: when they agreed, the teacher's answer was kept; when they disagreed, the checker's answer won. On blind exam `v3` (`n = 160`, written by two other model families), this mixed labeling outperformed checker-only labels by **+7.5 pts** (`73.1%` vs `65.6%`, 95% CI `+1.3` to `+14.4`).
2. **Whole-case trajectory SFT (`Krak CS-3`, public weights):** Trained on **1,695 complete multi-step trajectories** recording the thought line, native chat-template tool call, tool result, and final labeled answer, with loss applied at every model step. Code admitted a trajectory into training **only** if the final outcome matched the case key, the source label matched actual execution, and no tool call was fabricated. The base 9B model served as teacher *with* full working rules in its prompt; those rules were stripped from the student's prompt so operational habits had to move into the weights while company-specific policies (such as freshness thresholds) stayed in the case notes.

## Results

### 1. Whole-case agent (`Krak CS-3`, public weights)

All frozen exams below were written by other model families and opened once (seed 0; raw base was not measured on C/D):

| Evaluation | Cases | CS-1 (previous) | Krak CS-3 | Confident errors (CS-3) |
|---|---:|---:|---:|---:|
| Frozen exam C | 60 | 57 (95.0%) | **58 (96.7%)** | — |
| Frozen exam D | 60 | 57 (95.0%, 2 err) | **59 (98.3%)** | **0** |
| Frozen exams E + F combined | 404 | — | **378 (93.6%)** | 11 |
| Regression suite (10 sets, ref. B) | 1,620 | — | **1,481 (91.4%)** | 33 *(+42 unnecessary IDK)* |

### 2. Single-decision comparison (`Krak-0.3`, blind exam v4)

Same 240 situations written by three other model families; answer key never read by the author:

| Model and setup | Correct (n = 240) |
|---|---:|
| Krak-0.3 (9B) + 27B input checker | **84.2%** |
| Qwen3.5-27B with the same full tooling | 82.5% |
| Krak-0.3 (9B) fully local, no 27B component | **80.0%** |

The +1.7-point difference over 27B has a paired bootstrap 95% CI of `−2.1` to `+5.8`, which includes an advantage for either model. Removing the 27B input checker cost 4.2 points—**all** in one category: instructions disguised as rules inside company notes (`94% → 67%`).

### 3. General benchmarks (`Krak-0.3` vs base `Qwen3.5-9B`)

Paired `lm-eval` under identical vLLM settings, non-thinking mode, single seed:

| Benchmark | Questions evaluated | Base 9B | Krak-0.3 (9B) | Paired delta [95% CI] |
|---|---:|---:|---:|---:|
| MMLU | 5,700 / 14,042 | 80.1 | 80.2 | `+0.0 [−0.4, +0.5]` |
| ARC-Challenge | 1,172 | 55.7 | **57.7** | **`+2.0 [+0.9, +3.0]`** |
| Belebele-PL | 900 | 87.0 | 86.9 | `−0.1 [−1.0, +0.9]` |
| GSM8K | 1,319 | 85.2 | **88.3** | **`+3.1 [+1.5, +4.7]`** |
| IFEval | 541 | 82.4 | **86.0** | **`+3.5 [+0.9, +6.3]`** |

## Negative results (what failed and stayed rejected)

- **Post-SFT RL reward hacking:** One reinforcement learning round after SFT raised training reward while test accuracy dropped by **3.3 pts** and reaction to a newly supplied source fell from **0.76 to 0.47** (the model became stubborn). Rejected.
- **Self-distillation degraded calibration:** Four runs adding the model's own verified trajectories failed to beat reference B on the 1,620-case suite; every run increased confident errors from **33** to **36–41**. Rejected.
- **Regression gain that failed held-out exams (`CS-5x`):** Cleaning thought traces cut missed system lookups from **44 to 30** on the 10 regression sets, but dropped combined frozen E+F accuracy from **378/404** (11 confident errors) to **371/404** (14 confident errors). Kept CS-3.
- **Withdrawn probing claim:** A linear probe at layer 20 achieved **0.958 AUROC** on 240 controls (0.94–0.96 on unseen companies before generation), but asking the model directly via its answer-letter distribution scored **0.961** on the exact same controls. Withdrew the claim that the model "knew more inside than it said."
- **Seed variance is real:** Two seeds of the exact CS-3 recipe both passed all eight regression gates yet differed by **14/320** on system-only cases. Single-run deltas of that size are treated as unresolved noise.

## Evaluation discipline

- **Blind multi-family exams:** Other model families generated the frozen exams; each was opened once, and the `v4` key was never read.
- **Pre-committed criteria:** Success and stop/kill criteria were written and committed before every paid GPU run, with independent plan reviews across multiple model vendors before spending.
- **Cheapest control first:** Every result was paired with its simplest baseline (switching off a component or giving a plain prompt instruction).

## Data, weights, and limitations

- **Data provenance:** All companies are synthetic and were written by LLMs from my specifications; world knowledge questions come from the public PUGG dataset. No personal or client data was used.
- **Released artifacts:** Merged `Krak CS-3` weights (seed 0, Apache-2.0) are public at [zmarzlatko/krak-cs3](https://huggingface.co/zmarzlatko/krak-cs3). Training datasets and other checkpoints are not released.
- **Limitations:** Neither a statistically proven win over 27B nor equivalence is claimed. All evaluations are synthetic with no production deployment or human-written exam yet. General benchmarks for `Krak-0.3` and exams C/D for `CS-3` reflect a single training seed, and the raw base model was not scored on C/D.

## Quickstart

Run the minimal 12-case deterministic environment locally (Python 3.11+, standard library only):

```sh
cd example
python3 -m unittest -v
python3 run.py --policy oracle      # 12/12 reference
python3 run.py --policy notes_only  # 3/12 (3 confident errors on stale notes)
```

Or evaluate any OpenAI-compatible endpoint supporting native tool calls:

```sh
python3 run.py --policy openai --base-url http://localhost:8000/v1 --model YOUR_MODEL
```

[`example/`](example/) uses English notes and labels (`[NOTES]`, `[SYSTEM]`, `[IDK]`) for readability; [zmarzlatko/krak-cs3](https://huggingface.co/zmarzlatko/krak-cs3) was trained in Polish with the system prompt documented on its model card.
