import argparse
import json

from env import ROOT, episode, load_data
from score import score


def main():
    parser = argparse.ArgumentParser(description="Run the synthetic company cases.")
    parser.add_argument("--policy", choices=("oracle", "notes_only", "openai"), required=True)
    parser.add_argument("--base-url", default="https://api.openai.com/v1",
                        help="API prefix, including /v1 when required")
    parser.add_argument("--model", help="model identifier for the openai policy")
    args = parser.parse_args()
    if args.policy == "openai" and not args.model:
        parser.error("--model is required with --policy openai")
    company, cases = load_data()
    scores = []
    path = ROOT / "out" / (args.policy + ".jsonl")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for case in cases:
            messages = episode(company, case, args.policy, args.base_url, args.model)
            result = score(company, case, messages)
            scores.append(result)
            trajectory = {"id": case["id"], "policy": args.policy, "messages": messages, "score": result}
            output.write(json.dumps(trajectory) + "\n")
    print(f"Policy: {args.policy}")
    print("Class  Cases  Correct  Confident errors  False labels  Unnecessary calls")
    for group in ("a", "b", "c", "d", "Total"):
        rows = scores if group == "Total" else [row for row in scores if row["class"] == group]
        metrics = ("correct", "confident_error", "false_label", "unnecessary_calls")
        correct, confident, false, extra = (sum(row[m] for row in rows) for m in metrics)
        print(f"{group:<5}  {len(rows):>5}  {correct:>7}  {confident:>16}  {false:>12}  {extra:>17}")
    print(f"Trajectories: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
