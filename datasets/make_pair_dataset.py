"""
Builds the pair_dataset.json files that evaluate.py reads, from the EduAgent and DBE-KT22 releases.

    cd datasets
    python make_pair_dataset.py                                      # everything -> processed/
    python make_pair_dataset.py --max_pairs 5 --output_dir trial     # a few pairs each, for a cheap first run

This writes one folder per dataset and dimension, because evaluate.py reports a single score per run:

    processed/eduagent/{topic,difficulty,discrimination,distractor}/pair_dataset.json
    processed/dbe-kt22/{topic,difficulty,discrimination,distractor}/pair_dataset.json

Then, for each folder:

    cd qg-sms
    python evaluate.py --path ../datasets/processed/eduagent/difficulty --api_key [KEY] --eval

How pairs are chosen (paper section 4.1 and appendix A.2):
- Statistics come from real student answers, using the authors' own formulas in preprocess.py.
- Difficulty, discrimination and distractor pairs must differ by at least alpha (0.15, 0.15 and 2).
- EduAgent pairs two questions from the same lecture. Topic pairs must also come from different slides.
- DBE-KT22 pairs two questions that share a knowledge component (KC) and whose KCs differ by exactly one.
  The paper states this rule for topic pairs only; it gives no rule for difficulty and discrimination, so the
  same one is used here.

The number of topic pairs (both datasets) and EduAgent distractor pairs matches the paper exactly. The other
counts do not, because the paper does not describe those pairs fully enough to rebuild them.
"""

import argparse
import ast
import csv
import itertools
import json
import logging
import os
import random
import re
from collections import defaultdict
from html.parser import HTMLParser
from urllib.parse import unquote

from preprocess import QuestionProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
EDUAGENT_DIR = os.path.join(HERE, "eduagent", "EduAgent-main")
DBE_DIR = os.path.join(HERE, "dbe-kt22", "2_DBE_KT22_datafiles_100102_csv")

# The requirement texts are the ones in preprocess.py. "stat" is the field that preprocess.py fills in.
DIMENSIONS = {
    "difficulty": {
        "stat": "diff", "alpha": 0.15,
        "requirement": "the question that is easier to answer",
        "description": "An easier question has a higher proportion of students with a correct answer.",
    },
    "discrimination": {
        "stat": "disc", "alpha": 0.15,
        "requirement": "the question that has high discrimination",
        "description": "A question with higher discrimination is more effective at distinguishing between high-performing and low-performing students.",
    },
    "distractor": {
        "stat": "disteff", "alpha": 2,
        "requirement": "the question that has a higher number of effective distractors",
        "description": "An effective distractor is one that is chosen by at least 5% of the students taking the quiz.",
    },
}
TOPIC_REQUIREMENT = "the question that covers the target topic"  # paper section 4.1; not in preprocess.py

# Number of pairs in the paper's Table 2. It has no distractor results for DBE-KT22.
PAPER_COUNTS = {
    ("eduagent", "topic"): 217, ("eduagent", "difficulty"): 124,
    ("eduagent", "discrimination"): 61, ("eduagent", "distractor"): 75,
    ("dbe-kt22", "topic"): 286, ("dbe-kt22", "difficulty"): 162, ("dbe-kt22", "discrimination"): 93,
}


def read_csv(path, delimiter=","):
    with open(path, encoding="utf-8-sig", newline="") as fin:
        return list(csv.DictReader(fin, delimiter=delimiter))


def add_statistics(questions):
    """Adds 'diff', 'disc' and 'disteff' to every question, calculated by preprocess.py."""
    return QuestionProcessor(questions).process_all()


# --- EduAgent ---

def load_eduagent(folder):
    data = os.path.join(folder, "dataset")

    # transcript_map.py stores the transcripts and slide titles as Python literals. Read them without running the file.
    course = {}
    with open(os.path.join(folder, "transcript_map.py"), encoding="utf-8") as fin:
        for node in ast.parse(fin.read()).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                try:
                    course[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    pass  # a variable that only refers to the others

    slide_of_segment = {
        (int(float(r["course_name"])), int(float(r["transcript_id"]))): int(float(r["slide_id_from_zero"]))
        for r in read_csv(os.path.join(data, "course_material_slide.csv"))
    }
    slide_text = defaultdict(dict)
    for r in read_csv(os.path.join(data, "aoi_material_ext_slide.csv"), "\t"):
        key = (int(float(r["course_name"])), int(float(r["slide_id_from_zero"])))
        slide_text[key].setdefault(int(r["aoi_id"]), r["aoi_content"].strip())

    def learning_material(lecture):
        parts = []
        for slide, title in sorted(course["slide_summary_dict"][f"video_{lecture}"].items()):
            transcript = " ".join(
                segment["content"].strip() for segment in course[f"video_{lecture}_transcript"]
                if slide_of_segment[(lecture, int(segment["id"]))] == slide
            )
            content = " ".join(text for _, text in sorted(slide_text[(lecture, slide)].items()))
            parts.append(f"## SLIDE {slide + 1}: {title}\nTRANSCRIPT:\n{transcript}\n\nSLIDE CONTENT:\n{content}")
        return "\n\n".join(parts)

    answers = defaultdict(list)
    for r in read_csv(os.path.join(data, "student_answer_item_revised.csv")):
        answers[(int(r["video_id"]), int(r["question_id"].replace("test_q", "")))].append(r)

    materials = {}
    questions = []
    for r in read_csv(os.path.join(data, "student_question.csv"), "\t"):
        lecture, number = int(r["course_name"]), int(r["question_id"])
        if lecture not in materials:
            materials[lecture] = learning_material(lecture)
        choices = dict(
            re.match(r"([A-D]):\s*(.*)$", part.strip(), re.S).groups()
            for part in re.split(r"(?:,\s*|\s+)(?=[A-D]:\s)", r["choice_content"].strip())  # question 3_2 has no commas
        )
        if "".join(choices) != "ABCD":
            raise ValueError(f"Could not read the choices of EduAgent question {lecture}_{number}: {r['choice_content']}")
        questions.append({
            "q_id": f"{lecture}_{number}",
            "learning_mat_id": lecture - 1,
            "q_text": r["question_content"].strip() + "\n" + "\n".join(f"{l}) {text}" for l, text in choices.items()),
            "answer": f"{r['correct_answer'].strip()}: {choices[r['correct_answer'].strip()]}",
            "learning_mat": materials[lecture],
            "topic": course["slide_summary_dict"][f"video_{lecture}"][course["slide_map_question_id_dict"][f"video_{lecture}"][number]],
            "stud_perf": [{
                "s_id": int(a["student_id"]),
                "accuracy": "correct" if a["accuracy"] == "1" else "incorrect",
                # None for a blank answer, so that preprocess.py does not count it as a distractor
                "choice": f"{a['choice'].strip()}: {choices[a['choice'].strip()]}" if a["choice"].strip() else None,
            } for a in answers[(lecture, number)]],
        })
    return add_statistics(questions)


def eduagent_candidates(questions):
    """Yields (question, question, learning material id, learning material) for questions from the same lecture."""
    for q1, q2 in itertools.combinations(questions, 2):
        if q1["learning_mat_id"] == q2["learning_mat_id"]:
            yield q1, q2, q1["learning_mat_id"], q1["learning_mat"]


# --- DBE-KT22 ---

class QuestionText(HTMLParser):
    """
    Turns a question's HTML into plain text. The dataset's own plain-text column drops every formula and
    flattens the tables, which leaves some questions unanswerable ("Consider two transactions and ...").
    """

    def __init__(self):
        super().__init__()
        self.text = ""
        self.skipping = False
        self.cells = None  # the cells of the table row being read

    @classmethod
    def convert(cls, html):
        parser = cls()
        parser.feed(html)
        parser.close()
        lines = (re.sub(r"\s+", " ", line).strip() for line in parser.text.split("\n"))
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

    def add(self, text):
        if self.cells:
            self.cells[-1] += text.replace("\n", " ")
        else:
            self.text += text

    def handle_data(self, data):
        if not self.skipping:
            self.add(re.sub(r"\s+", " ", data))

    def handle_starttag(self, tag, attrs):
        if tag == "style":
            self.skipping = True
        elif tag == "tr":
            self.cells = []
        elif tag in ("td", "th"):
            if self.cells is None:  # questions 210 and 216 are missing some <tr> tags
                self.cells = []
            self.cells.append("")
        elif tag == "img":  # every image in the dataset is a LaTeX formula, written in its URL
            latex = unquote(dict(attrs)["src"].split("?", 1)[1])
            latex = re.sub(r"\\(bf|large|color\{red\})(?![A-Za-z])", "", latex).strip()
            transaction = re.fullmatch(r"T_\{(\d)\}", latex)
            self.add(f" T{transaction[1]} " if transaction else f" ${latex}$ ")
        elif tag in ("br", "table", "h2", "div"):
            self.add("\n")

    def handle_endtag(self, tag):
        if tag == "style":
            self.skipping = False
        elif tag == "tr" and self.cells is not None:
            row = "| " + " | ".join(re.sub(r"\s+", " ", cell).strip() for cell in self.cells) + " |\n"
            self.cells = None
            self.text += row
        elif tag in ("br", "table", "h2"):  # the dataset writes many line breaks as </br>
            self.add("\n")


def first_valid_attempts(transactions, correct_choice):
    """
    Keeps each student's first answer to each question, then drops answers graded with an answer key that was
    later corrected (questions 168, 209 and 216, all before December 2020). Those grades contradict the final key.
    """
    first = {}
    for t in sorted(transactions, key=lambda t: (t["start_time"], int(t["id"]))):
        first.setdefault((t["student_id"], t["question_id"]), t)

    by_question = defaultdict(list)
    for t in first.values():
        by_question[t["question_id"]].append(t)

    kept = {}
    for q_id, answers in by_question.items():
        def contradicts_key(t):
            return (t["answer_state"] == "true") != (t["answer_choice_id"] == correct_choice[q_id])
        wrong = [t for t in answers if contradicts_key(t)]
        if len(wrong) > 0.01 * len(answers):  # the key changed: use only the answers given after that
            changed = max(t["start_time"] for t in wrong)
            kept[q_id] = [t for t in answers if t["start_time"] > changed]
        else:  # at most a stray record or two
            kept[q_id] = [t for t in answers if not contradicts_key(t)]
    return kept


def load_dbe(folder):
    tables = {name: read_csv(os.path.join(folder, name + ".csv"))
              for name in ("Questions", "Question_Choices", "KCs", "Question_KC_Relationships", "Transaction")}
    kcs = {r["id"]: r for r in tables["KCs"]}
    question_kcs, choices = defaultdict(set), defaultdict(list)
    for r in tables["Question_KC_Relationships"]:
        question_kcs[r["question_id"]].add(r["knowledgecomponent_id"])
    for r in sorted(tables["Question_Choices"], key=lambda r: int(r["id"])):
        choices[r["question_id"]].append(r)
    correct_choice = {r["question_id"]: r["id"] for r in tables["Question_Choices"] if r["is_correct"].lower() == "true"}
    answers = first_valid_attempts(tables["Transaction"], correct_choice)

    questions = []
    for r in sorted(tables["Questions"], key=lambda r: int(r["id"])):
        labelled = {c["id"]: f"{letter}: {c['choice_text'].strip()}" for letter, c in zip("ABCDEFGH", choices[r["id"]])}
        ids = sorted(question_kcs[r["id"]], key=int)
        questions.append({
            "q_id": r["id"],
            "learning_mat_id": "_".join(ids),
            "q_text": QuestionText.convert(r["question_rich_text"]) + "\n" + "\n".join(text.replace(": ", ") ", 1) for text in labelled.values()),
            "answer": labelled[correct_choice[r["id"]]],
            "learning_mat": "\n\n".join(f"## {kcs[i]['name'].strip()}\n{kcs[i]['description'].strip()}" for i in ids),
            "topic": "; ".join(kcs[i]["name"].strip() for i in ids),
            "kcs": set(ids),
            "stud_perf": [{
                "s_id": t["student_id"],
                "accuracy": "correct" if t["answer_state"] == "true" else "incorrect",
                "choice": labelled.get(t["answer_choice_id"]),
            } for t in answers[r["id"]]],
        })
    return add_statistics(questions)


def dbe_candidates(questions):
    """
    Yields (question, question, learning material id, learning material) for questions that share a KC and
    whose KCs differ by exactly one. The learning material is the union of both questions' KCs; since one
    question always has all of the other's KCs plus one more, that is simply the material of the larger one.
    """
    for q1, q2 in itertools.combinations(questions, 2):
        if q1["kcs"] & q2["kcs"] and len(q1["kcs"] ^ q2["kcs"]) == 1:
            larger = max(q1, q2, key=lambda q: len(q["kcs"]))
            yield q1, q2, larger["learning_mat_id"], larger["learning_mat"]


# --- Pairs ---

def make_pairs(candidates, dimension, rng):
    """Returns the pairs for one dimension, in random question order, labelled with the better question."""
    pairs = []
    for q1, q2, l_id, learning_mat in candidates:
        if rng.random() < 0.5:
            q1, q2 = q2, q1
        if dimension == "topic":
            if q1["topic"] == q2["topic"]:
                continue
            label = rng.choice([1, 2])  # as in the paper: either question can be the target
            requirement = TOPIC_REQUIREMENT
            description = f"The target topic is: {(q1 if label == 1 else q2)['topic']}"
            extra = {}
        else:
            d = DIMENSIONS[dimension]
            value_1, value_2 = float(q1[d["stat"]]), float(q2[d["stat"]])
            if abs(value_1 - value_2) < d["alpha"]:
                continue
            label = 1 if value_1 > value_2 else 2
            requirement, description = d["requirement"], d["description"]
            extra = {"value_1": round(value_1, 4), "value_2": round(value_2, 4)}
        pairs.append({
            "test_id": f"{q1['q_id']}-{q2['q_id']}",
            "l_id": l_id,
            "learning_mat": learning_mat,
            "question_1": q1["q_text"],
            "question_2": q2["q_text"],
            "label": label,
            "requirement": requirement,
            "requirement_description": description,
            # Not used by evaluate.py or shown to the LLM, but copied to eval_result.json for later analysis
            "dimension": dimension,
            **extra,
        })
    return pairs


DATASETS = {
    "eduagent": (load_eduagent, eduagent_candidates, EDUAGENT_DIR),
    "dbe-kt22": (load_dbe, dbe_candidates, DBE_DIR),
}


def main():
    parser = argparse.ArgumentParser(description="Builds pair_dataset.json files from the EduAgent and DBE-KT22 datasets.")
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--output_dir", default=os.path.join(HERE, "processed"))
    parser.add_argument("--max_pairs", type=int, default=None, help="Keep only this many random pairs per folder, for a cheap trial run.")
    parser.add_argument("--seed", type=int, default=42, help="Sets the question order, the topic targets and the --max_pairs sample.")
    args = parser.parse_args()
    if args.max_pairs is not None and args.max_pairs < 1:
        parser.error("--max_pairs must be at least 1")
    logging.getLogger().setLevel(logging.WARNING)  # preprocess.py logs every step
    csv.field_size_limit(10 ** 9)

    print(f"{'dataset':10s} {'dimension':15s} {'pairs':>6s} {'paper':>6s} {'label=1':>8s}")
    for dataset in DATASETS if args.dataset == "all" else [args.dataset]:
        load, find_candidates, folder = DATASETS[dataset]
        candidates = list(find_candidates(load(folder)))
        for dimension in ("topic", *DIMENSIONS):
            rng = random.Random(f"{args.seed}/{dataset}/{dimension}")
            pairs = make_pairs(candidates, dimension, rng)
            if args.max_pairs is not None and args.max_pairs < len(pairs):
                pairs = rng.sample(pairs, args.max_pairs)
            out = os.path.join(args.output_dir, dataset, dimension)
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "pair_dataset.json"), "w", encoding="utf-8") as fout:
                json.dump(pairs, fout, indent=2, ensure_ascii=False)
            ones = sum(p["label"] == 1 for p in pairs)
            print(f"{dataset:10s} {dimension:15s} {len(pairs):6d} {PAPER_COUNTS.get((dataset, dimension), '-'):>6} {ones / len(pairs):8.0%}")
    print(f"\nSaved under {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
