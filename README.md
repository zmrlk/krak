# Krak

A warehouse note says there are 85 rims left. The note is eight days old, and this company checks stock figures after seven days. Its inventory system says 63. Both numbers appear in the example. The answer to “How many are left?” depends on which source the model uses.

I trained Krak CS-3 to handle questions like this in Polish. It is a LoRA fine-tune of Qwen3.5-9B. The model can look up a record, answer from a dated note or say it couldn't find the value. Its answer includes a short label indicating where the information came from. [Model weights and Polish prompt](https://huggingface.co/zmarzlatko/krak-cs3)

## What I measured

On two held-out sets of fictional company cases (E and F), both models had access to the same tools. The base Qwen received the full operating instructions. CS-3 received a shorter prompt. Each company supplied its own rules in the case notes.

| Model | Correct out of 404 | Confident errors | Wrong source labels |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B | 312 | 66 | 77 |
| Krak CS-3 | 378 | 11 | 4 |

CS-3 still gave 11 confident wrong answers. In six cases it said it didn't know even though the answer was available. These results come from synthetic cases in Polish, using one CS-3 checkpoint. I haven't tested it in a live company.

On two smaller exams CS-3 answered 58 of 60 cases correctly on C and 59 of 60 on D. I didn't run the base Qwen on either. A later checkpoint, CS-5x, missed fewer lookups during development but got 371 of 404 right on E and F, with 14 confident errors. I kept CS-3.

Across ten development and regression sets (1,620 cases), CS-3 gave 1,481 correct answers, 33 confident errors and 42 unnecessary “I don’t know” answers. Those sets were used during development.

## Training

The training set contains 1,695 rows. A case can take several rows as the model calls a tool, reads its reply and decides what to do next. The base Qwen generated examples with the working instructions in its prompt. I also used successful runs from an earlier checkpoint, CS-1. I checked answers against the case records and tool calls before adding them to training. In the final addition, 129 cases where the answer was only in the company system supplied 287 rows.

An earlier experiment, Krak-0.3, asked the model to make a single decision per case. On a separate 240-case test it scored 80.0% on its own and 84.2% with a 27B input checker. Qwen3.5-27B with the same tooling scored 82.5%. The estimated difference was 1.7 percentage points (95% interval −2.1 to +5.8), too small to establish which system performed better.

## Run the example

The [example](example/) contains 12 cases in English, the company records and a scorer. Python 3.11 or newer is enough to run both scripted policies offline.

```sh
cd example
python3 -m unittest -v
python3 run.py --policy oracle
python3 run.py --policy notes_only
```

The oracle uses the case key and scores 12/12. The notes-only script scores 3/12. These commands exercise the scorer. To try a model, the [example instructions](example/README.md) include a command for a tool-capable chat endpoint. The research scores above came from the Polish evaluation environment.
