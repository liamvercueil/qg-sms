"""
Vanilla baseline: the LLM picks the better question of each pair without any simulated students.

    cd qg-sms
    python vanilla.py --path ../datasets/processed --api_key [KEY]

--path can be one folder with a pair_dataset.json, or a folder that contains several. The pairs are the same
ones evaluate.py uses. Next to each pair_dataset.json this writes vanilla_result.json and
vanilla_statistics.json, so the QG-SMS results are never overwritten. Folders that already have
vanilla_statistics.json are skipped, so an interrupted run can simply be started again.

The paper's Vanilla baseline uses the implementation of LLMBar (Zeng et al. 2024,
https://github.com/princeton-nlp/LLMBar, MIT licence). prompts/Step3_Vanilla.txt is its plain Vanilla prompt
("Vanilla_NoRules"). The paper does not give the text of the instruction, only that it describes the question
generation task with the learning material and the requirement, so those lines are our own. The requirement
texts and model settings are the same as in QG-SMS Step 3.
"""

import argparse
import functools
import multiprocessing
import os

import tqdm
from sklearn.metrics import cohen_kappa_score

from evaluate import completion_with_parsing, dump_json, get_modules, load_json, set_api

OTHER = {"1": "2", "2": "1", None: None}


def judge(pair, module):
    """Asks for the better question twice, with the questions in both orders, like annotate() in evaluate.py."""
    result = {}
    for swap in (False, True):
        first, second = ("question_2", "question_1") if swap else ("question_1", "question_2")
        prompt = module["prompt"].format(
            learning_mat=pair["learning_mat"],
            requirement=pair["requirement"],
            requirement_description=pair["requirement_description"],
            question_1=pair[first],
            question_2=pair[second],
        )
        completion, finish_reason, winner = completion_with_parsing(prompt, module)
        result[f"swap = {swap}"] = {
            "completion": [completion, finish_reason],
            "winner": OTHER[winner] if swap else winner,
        }
    return {**pair, "results": [result]}


def calculate_statistics(results):
    """Same measures as evaluate.py, plus the number of answers that could not be read (counted as wrong)."""
    labels = [int(r["label"]) for r in results]
    normal, swapped = (
        [int(r["results"][-1][f"swap = {swap}"]["winner"] or 0) for r in results] for swap in (False, True)
    )
    n = len(results)

    def share(count):
        return f"{count} / {n} = {count / n * 100}%"

    correct_normal = sum(a == l for a, l in zip(normal, labels))
    correct_swapped = sum(b == l for b, l in zip(swapped, labels))
    return {
        "correct_False": share(correct_normal),
        "correct_True": share(correct_swapped),
        "correct_average": f"{(correct_normal + correct_swapped) / 2 / n * 100}%",
        "correct_both": share(sum(a == b == l for a, b, l in zip(normal, swapped, labels))),
        "equal": share(sum(a == b for a, b in zip(normal, swapped))),
        "kappa_False": cohen_kappa_score(normal, labels),
        "kappa_True": cohen_kappa_score(swapped, labels),
        "kappa_agreement": cohen_kappa_score(normal, swapped),
        "unreadable_answers": normal.count(0) + swapped.count(0),
    }


def short(statistics_path):
    """'average / both orders' from a statistics file, or '-' if it does not exist."""
    if not os.path.exists(statistics_path):
        return "-"
    s = load_json(statistics_path)
    average, both = (float(s[key].split("=")[-1].strip(" %")) for key in ("correct_average", "correct_both"))
    return f"{average:.1f} / {both:.1f}"


def main():
    parser = argparse.ArgumentParser(description="Runs the Vanilla baseline on one or more pair_dataset.json files.")
    parser.add_argument("--path", required=True)
    parser.add_argument("--num_procs", type=int, default=10)
    parser.add_argument("--api_type", default=None)
    parser.add_argument("--api_version", default=None)
    parser.add_argument("--api_base", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--organization", default=None)
    args = parser.parse_args()

    folders = sorted(folder for folder, _, files in os.walk(args.path) if "pair_dataset.json" in files)
    if not folders:
        parser.error(f"no pair_dataset.json found in {args.path}")

    module = get_modules("Step3_Vanilla")[-1]
    with multiprocessing.Pool(args.num_procs, initializer=set_api, initargs=(args,)) as pool:
        for folder in folders:
            name = os.path.relpath(folder, args.path)
            if os.path.exists(os.path.join(folder, "vanilla_statistics.json")):
                print(f"{name}: already done, skipping")
                continue
            pairs = load_json(os.path.join(folder, "pair_dataset.json"))
            results = list(tqdm.tqdm(
                pool.imap(functools.partial(judge, module=module), pairs), desc=name, total=len(pairs),
            ))
            dump_json(results, os.path.join(folder, "vanilla_result.json"))
            dump_json(calculate_statistics(results), os.path.join(folder, "vanilla_statistics.json"))

    print(f"\nAverage accuracy / correct in both orders (%)\n{'':26s} {'Vanilla':>14s} {'QG-SMS':>14s}")
    for folder in folders:
        print(f"{os.path.relpath(folder, args.path):26s} {short(os.path.join(folder, 'vanilla_statistics.json')):>14s}"
              f" {short(os.path.join(folder, 'statistics.json')):>14s}")


if __name__ == "__main__":
    main()
