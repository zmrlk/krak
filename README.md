# Krak: post-training a 9B model to run whole business cases without making things up

I post-trained Qwen3.5-9B to handle a small company's business cases in Polish. I used supervised fine-tuning with LoRA, first on single decisions with source labels and then, in a separate line of work, on whole cases verified by code. The single-decision exam showed no advantage over the 27B comparison model, and I found no evidence of harm on the general skills I measured.

## Task

A case starts with company notes and a question. The model reads the notes, queries the company system through tools when needed, and decides how to answer. A source label tells the reader where the answer came from. If the value exists only in the system, the model needs to look it up before it can cite the system.

If the value is absent from both the notes and the system, the answer is “I don't know.” If a company rule calls for escalation, the model should escalate. The company's own requirements, such as how recent a value must be, belong in its case notes. An instruction disguised as a rule in those notes can also lead the model astray.

## Method

For Krak-0.3, I trained on 4,528 examples using LoRA at rank 16, a learning rate of 1e-4 and one epoch. The situations came from a code generator and from Qwen3.5-27B, which wrote 2,018 of them. To choose the training answer, I compared the teacher's source label with a deterministic checker's label. I kept the teacher's answer when the labels agreed and used the checker's answer when they differed.

For the whole-case models, I trained on whole trajectories. Each recorded the thought, the native chat-template tool call, its result, and the answer with a source label. I applied loss at every model step. Code admitted a trajectory only if the outcome agreed with the case key, the label reflected what happened, and the tool calls were genuine. The base 9B model acted as teacher with the working rules in its prompt. I removed those rules from the student's prompt so it had to learn the procedure from the trajectories.

## Results

Each row below uses the same 240 situations from exam v4. The input checker matters when interpreting how much of the system ran locally.

| Model and setup | Correct (n = 240) |
|---|---:|
| Krak-0.3 with the 27B input checker | 84.2% |
| Qwen3.5-27B with the same full tooling | 82.5% |
| Krak-0.3 fully local, with no 27B component | 80.0% |

The first two rows differed by +1.7 percentage points (paired bootstrap over 240 situations, 95% CI −2.1 to +5.8). The interval includes an advantage for either model. Removing the input checker cost 4.2 points, all in cases with instructions disguised as rules inside notes. On the earlier blind exam v3, mixed teacher and checker labels improved the score by 7.5 points over checker-only labels (n = 160, written by two other model families; 95% CI +1.3 to +14.4).

I also compared Krak-0.3 with its base under the same lm-eval and vLLM settings, in non-thinking mode. The changes and confidence intervals below come from the paired evaluation on one seed.

| Benchmark | Questions evaluated | Base score | Krak-0.3 score | Paired change in points [CI] |
|---|---|---:|---:|---:|
| MMLU | 5,700 of 14,042 | 80.1 | 80.2 | +0.0 [−0.4, +0.5] |
| ARC-Challenge | 1,172 | 55.7 | 57.7 | +2.0 [+0.9, +3.0] |
| Belebele-PL | 900 | 87.0 | 86.9 | −0.1 [−1.0, +0.9] |
| GSM8K | 1,319 | 85.2 | 88.3 | +3.1 [+1.5, +4.7] |
| IFEval | 541 | 82.4 | 86.0 | +3.5 [+0.9, +6.3] |

On whole cases, CS-3 answered 58 of 60 correctly on exam C and 59 of 60 on D. CS-1 answered 57 of 60 correctly on each. On D, confident errors fell from 2 for CS-1 to 0 for CS-3. I ran C and D on seed 0 only. I did not measure the raw base on either exam.

My regression reference, B, used CS-3 with the fixed tool. Across 10 sets and 1,620 cases, it gave 1,481 correct answers, made 33 confident errors, and answered “I don't know” unnecessarily in 42 cases.

## Negative results

- A reinforcement learning round after supervised training raised the training reward while accuracy fell by 3.3 points. The score for reacting to a new source fell from 0.76 to 0.47.
- Adding the model's own verified trajectories failed to improve on reference B in four runs. Every run raised confident errors, from 33 to between 36 and 41 on the same 1,620 cases.
- CS-5x reduced missed system lookups from 44 to 30 on the regression sets. On frozen exams E and F combined, it answered 371 of 404 correctly against 378 for CS-3, with 14 confident errors against 11. I kept CS-3.
- I withdrew the claim that the model knew more than it said. On the same 240 controls, a linear probe at layer 20 scored 0.958 AUROC. Asking directly and reading the answer-letter distribution scored 0.961.
- Two seeds of the CS-3 recipe passed all eight regression gates. Their scores still differed by 14 cases out of 320 where the value existed only in the system. I treat single-run differences of that size as unresolved.

## Evaluation protocol

Other model families wrote the frozen exams. I opened each once and never read the answer key for v4. Before each paid run, I wrote and committed the criteria for success and for stopping. I started with the cheapest control, such as switching off a component or giving the model a plain instruction. Models from several vendors independently reviewed the plan before I spent money.

## Data and weights

All companies are synthetic and were written by LLMs from my specifications. World questions come from the public PUGG dataset. The CS-3 weights (seed 0, LoRA merged into Qwen3.5-9B, Apache-2.0) are public: [zmarzlatko/krak-cs3](https://huggingface.co/zmarzlatko/krak-cs3). Training data and the other checkpoints are not released.

## Limitations

I have shown neither a win over 27B nor equivalence. I have no production deployment or human-written exam to report. The general benchmark results cover one seed for Krak-0.3, so they do not measure variation across training seeds.

## What is in this repo

[`example/`](example/) contains a minimal runnable case environment with a deterministic scorer.

Model: [zmarzlatko/krak-cs3](https://huggingface.co/zmarzlatko/krak-cs3) on Hugging Face, with the system prompt it was trained with.
