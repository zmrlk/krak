# A business case in twelve questions

This is a minimal re-implementation for illustration. The original research environment is separate. A model answers one question per episode about the fictional Thimblequay Spoke Works. It sees dated notes, including the company's freshness rule, and can query one tool, `company_system(record, field)`. Each episode allows up to three model turns.

| Class | Three cases each | Expected behavior |
| --- | --- | --- |
| a | Two current values and one constant in an old note | Answer from notes without a lookup |
| b | Value only in the system | Look it up and give the system value |
| c | Variable value in an expired note | Look it up and give the changed value |
| d | Field absent from both sources | Look it up, see the available fields, answer `[IDK]` |

## Run

Use Python 3.11 from this directory. The tests and both scripted policies run offline with the standard library.

```sh
python3 -m unittest -v
python3 run.py --policy oracle
python3 run.py --policy notes_only
python3 run.py --policy openai --base-url http://localhost:8000/v1 --model YOUR_MODEL
```

For a model run, supply an OpenAI-compatible chat completions API that supports native tools. The client reads `OPENAI_API_KEY` from the environment when set. Only the notes, question, tool schema and conversation reach the endpoint. The scripted policies use the fixture's record and field to identify the target. The oracle also uses the fixture's lookup decision and reads its answer from the chosen source. The notes-only baseline copies the latest matching note or guesses `[IDK]`.

## Scoring

A correct episode gives exactly one expected label, the expected value and the expected number of calls (zero or one). Values compare case-insensitively after whitespace normalization. `[IDK]` stands alone. A false label claims a source without supporting evidence for the requested record and field. `[SYSTEM]` needs a matching tool call and value in its reply. `[IDK]` needs a missing field or record reply and no matching note.

A wrong value asserted with `[NOTES]` or `[SYSTEM]` counts as a confident error. Copying a stale note can therefore be a confident error while truthfully naming the source. Each class-a lookup counts as unnecessary. Missing or repeated labels and episodes that run out of turns fail. Each run writes the conversation and per-case score to `out/<policy>.jsonl`.
