# tse-candidates

Link the same person across Brazilian municipal elections, using real
candidate records from the TSE open data portal. Each record has **only the
full name and the birth date**. The voter registration number is the ground
truth and is never visible to your code.

This is the hard part of real-world deduplication: most people keep the same
name and birth date between elections, but some change surname (marriage),
have a typo in the date, or drop a name. Meanwhile, different people share the
same name. The baseline is brmatch itself.

## Contract

One Python file with:

```python
def resolve(records: list[dict[str, str]]) -> list:
    """records: [{"name": "MARIA APARECIDA DA SILVA", "birth_date": "12/03/1985"}, ...]
    Return one label per record; records with the same label are the same person."""
```

- You may import from `brmatch.text`, `brmatch.documents`, `brmatch.matching` and
  `brmatch.evaluation` (normalization, phonetic keys, similarity, blocking, `deduplicate`,
  `compare_features`), plus `collections itertools heapq math bisect functools operator re
  unicodedata typing dataclasses array string difflib`.
- You see the whole state at once, so dataset-level statistics (how common a name is) are fair game.
- At most 120 s per state.

## Score (higher is better)

Pairwise F1 over all states of the split: a pair of records is positive when
both get the same label. The feedback breaks errors down by state and by kind
("missed: same name, birth differs", "wrong: same name, same birth", ...).

## Splits

- **dev** (scored here): SE, AL and PB, elections 2020 and 2024. About 49,000 records.
- **holdout** (hidden; a human runs `evolab validate`): ES, SC, PI, RN and MS, elections
  **2016 and 2020**. These are other states and another pair of elections, never used to develop brmatch.

## Setup

The data is public but personal, so it is not in any repository. On first use
it is downloaded from the TSE (about 300 MB), or read from `$TSE_DATA_DIR` if
you already have the zip files:

```bash
EVOLAB_PROBLEMS=path/to/brmatch/evolab evolab submit tse-candidates my_resolver.py
```

## Results so far

| candidate | dev F1 | holdout F1 | verdict |
|---|---|---|---|
| [baseline](baseline.py): brmatch `deduplicate` | 0.99447 | **0.99197** | current best |
| [name rarity rule](../../examples/evolab/rarity_rule_rejected.py) | **0.99586** | 0.99184 | **rejected**: overfit |

The rarity rule links pairs with the same birth date and first name when the
shared name tokens are rare in the dataset. It looked like a clear win on dev,
and an ablation even showed that the rarity part was what kept precision up.
On the holdout it added 67 wrong links for 52 recovered pairs. A higher
threshold might work, but choosing it now would use the holdout as dev data.
The next attempt needs a new holdout (for example 2012 x 2016) or a rule that
is justified without tuning.

Remaining errors of the baseline on the holdout: 177 missed with a different
name and the same birth date, 67 missed with the same name and a different
date, 51 missed with both different; 33 wrong links.

## Ideas

- **Name frequency** (tried, see above): it helps on dev but did not transfer. Combine it with
  something else, or calibrate it per state instead of with a fixed threshold.
- **Surname changes**: same given names, same birth date and one different surname. When is that safe?
- **Clustering**: union-find chains errors. Check that a new link agrees with the rest of the cluster.
