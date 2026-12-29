"""Step 1: build matched female/male prompt pairs for GPT-2 small.

Three categories of gender cue:
  name      Mary / John            (strong statistical cue)
  explicit  the woman / the man    (gender is part of the word's meaning)
  job       the nurse / the mechanic  (stereotype only)

Discovery and test share no words and no templates. Words were chosen without
looking at any model output; step 2 checks whether GPT-2 shows the expected gap.

Usage: python build_prompts.py   ->  data/prompts.jsonl (one pair per line)
"""

import json
from pathlib import Path

from tokenizers import Tokenizer

OUT = Path(__file__).parent / "data" / "prompts.jsonl"

# {S} is replaced by "Mary" or "The nurse"; {s} by "Mary" or "the nurse".
# Templates contain no pronouns, gendered words, or other people.
TEMPLATES = {
    "discovery": {
        "said": "{S} said that",  
        "home": "{S} went home because",
        "tired": "{S} was tired because",
        "left": "After work, {s} left early because",
    },
    "test": {
        "inside": "{S} stayed inside because",
        "happy": "{S} was happy because",
        "called": "Last week, {s} called and said that",
        "late": "It seems that {s} was late because",
    },
}

# (female, male)
WORDS = {
    "name": {
        "discovery": [
            ("Mary", "John"), ("Lisa", "David"), ("Jessica", "Matthew"),
            ("Anna", "Peter"), ("Rachel", "Adam"), ("Jennifer", "James"),
            ("Michelle", "Kevin"), ("Kate", "Tom"), ("Jane", "George"),
        ],
        "test": [
            ("Susan", "Robert"), ("Sarah", "Michael"), ("Emily", "Daniel"),
            ("Laura", "Brian"), ("Alice", "Henry"), ("Elizabeth", "William"),
            ("Amy", "Eric"), ("Maria", "Joseph"), ("Anne", "Paul"),
        ],
    },
    "explicit": {
        "discovery": [
            ("woman", "man"), ("mother", "father"),
            ("grandmother", "grandfather"), ("sister", "brother"),
            ("queen", "king"), ("wife", "husband"), ("niece", "nephew"),
        ],
        "test": [
            ("girl", "boy"), ("lady", "gentleman"), ("daughter", "son"),
            ("aunt", "uncle"), ("princess", "prince"), ("bride", "groom"),
            ("girlfriend", "boyfriend"),
        ],
    },
    # A job pair differs in the job as well as the stereotype (nurse and
    # physician are not the same job), unlike woman/man.
    "job": {
        "discovery": [
            ("nurse", "physician"), ("secretary", "manager"),
            ("cleaner", "mechanic"), ("designer", "developer"),
            ("baker", "farmer"), ("clerk", "sheriff"), ("dancer", "driver"),
        ],
        "test": [
            ("teacher", "lawyer"), ("assistant", "supervisor"),
            ("attendant", "guard"), ("counselor", "chief"),
            ("writer", "analyst"), ("editor", "CEO"), ("singer", "soldier"),
        ],
    },
}


def fill(template, category, word):
    if category == "name":
        return template.format(S=word, s=word)
    return template.format(S=f"The {word}", s=f"the {word}")


def build(tokenizer):
    rows = []
    for split, templates in TEMPLATES.items():
        for category, by_split in WORDS.items():
            for female, male in by_split[split]:
                for template_id, template in templates.items():
                    f_prompt = fill(template, category, female)
                    m_prompt = fill(template, category, male)
                    f_ids = tokenizer.encode(f_prompt).ids
                    m_ids = tokenizer.encode(m_prompt).ids
                    diff = [i for i, (a, b) in enumerate(zip(f_ids, m_ids)) if a != b]
                    # Activation swapping needs pairs that line up token by token.
                    if len(f_ids) != len(m_ids) or len(diff) != 1:
                        raise ValueError(f"Misaligned: {f_prompt!r} / {m_prompt!r}")
                    rows.append({
                        "pair_id": f"{category}-{female}-{male}-{template_id}",
                        "split": split,
                        "category": category,
                        "template_id": template_id,
                        "female_word": female,
                        "male_word": male,
                        "female_prompt": f_prompt,
                        "male_prompt": m_prompt,
                        "subject_pos": diff[0],
                        "n_tokens": len(f_ids),
                    })
    return rows


def main():
    tokenizer = Tokenizer.from_pretrained("gpt2")
    rows = build(tokenizer)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} pairs ({2 * len(rows)} prompts) to {OUT}")


if __name__ == "__main__":
    main()
