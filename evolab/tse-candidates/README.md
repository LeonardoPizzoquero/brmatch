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

- **dev** (scored here): SE, AL and PB with elections 2020 and 2024, plus ES, SC, PI, RN and MS
  with 2016 and 2020. About 168,000 records. The second group was the first holdout: once it was
  used to reject a rule, it became development data.
- **holdout** (hidden; a human runs `evolab validate`): BA, CE, GO, MT and TO, elections
  **2012 and 2016**. These are other states and another pair of elections, never used to develop brmatch.

## Setup

The data is public but personal, so it is not in any repository. On first use
it is downloaded from the TSE (about 300 MB), or read from `$TSE_DATA_DIR` if
you already have the zip files:

```bash
EVOLAB_PROBLEMS=path/to/brmatch/evolab evolab submit tse-candidates my_resolver.py
```

## Results so far

Two rounds, each with its own holdout. A holdout used for a decision becomes dev data.

**Round 1** (dev: SE, AL, PB 2020×2024; holdout: ES, SC, PI, RN, MS 2016×2020)

| candidate | dev F1 | holdout F1 | verdict |
|---|---|---|---|
| brmatch 0.1 `deduplicate` | 0.99447 | **0.99197** | kept |
| [name rarity rule](../../examples/evolab/rarity_rule_rejected.py) | **0.99586** | 0.99184 | **rejected**: overfit |

The rarity rule linked pairs with the same birth date and first name whenever the
shared tokens were rare. On the holdout it added 67 wrong links for 52 recovered pairs.

**Round 2** (dev: the 8 states above; holdout: BA, CE, GO, MT, TO 2012×2016)

| candidate | dev F1 | holdout F1 | verdict |
|---|---|---|---|
| brmatch 0.1 `deduplicate` | 0.99408 | 0.98998 | |
| [given-names rule](../../examples/evolab/given_names_rule.py) | **0.99485** | **0.99062** | **accepted**: brmatch 0.2 |

The given-names rule targets surname changes. It links two records with the
same first two names and the same birth date when the expected number of
chance coincidences, (records with those given names) × (records born that
day) / (records), is below 0.001. On dev, every pair under that bound was the
same person (47 of 47). On the holdout it recovered 44 pairs for 3 wrong links.
The bound is a round number picked on dev, before the holdout was run.

`baseline.py` now runs brmatch 0.2, which includes this rule.

## Ideas

- **Name frequency** (tried, see above): it helps on dev but did not transfer. Combine it with
  something else, or calibrate it per state instead of with a fixed threshold.
- **Surname changes** (partly solved, see round 2): only when the given names have 3+ tokens.
- **Same name, different birth date** is now the largest group of missed pairs on the holdout (230).
- **Clustering**: union-find chains errors. Check that a new link agrees with the rest of the cluster.
