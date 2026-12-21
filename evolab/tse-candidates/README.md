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
- At most 120 s of CPU per state.

## Score (higher is better)

Pairwise F1 over all states of the split: a pair of records is positive when
both get the same label. The feedback breaks errors down by state and by kind
("missed: same name, birth differs", "wrong: same name, same birth", ...).

## Splits

- **dev** (scored here): 117 instances. Municipal elections: SE, AL and PB with 2020 and 2024; ES, SC,
  PI, RN and MS with 2016 and 2020; BA, CE, GO, MT and TO with 2012 and 2016; PE, PA, MA, PR and RS
  with 2008 and 2012; MG, RJ, AM, RO and AC with 2004 and 2008; SP, AP, RR, RS, PE, GO, MT, PB, BA,
  PR, CE, SC and PA with 2000 and 2004. General elections, all 27 units: 2018 and 2022, 2010 and
  2014, 2002 and 2006. Most of these were holdouts of earlier rounds: once a holdout is used for a
  decision, it becomes development data.
- **holdout** (hidden; a human runs `evolab validate`): **municipal elections of 2000 and 2004** in
  MG, RJ, MA, ES and AM. Never used yet.

`evolab evolve` shows the agent `matching.py` and `text.py` (declared as `context` in
`problem.toml`), so it can build on brmatch's internals.

## Setup

The data is public but personal, so it is not in any repository. On first use
it is downloaded from the TSE (about 300 MB), or read from `$TSE_DATA_DIR` if
you already have the zip files:

```bash
EVOLAB_PROBLEMS=path/to/brmatch/evolab evolab submit tse-candidates my_resolver.py
```

## Results so far

Nine rounds, each with its own holdout. A holdout used for a decision becomes dev data.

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

**Round 3: autonomous** (dev: the 13 states above; holdout: PE, PA, MA, PR, RS 2008×2012)

The first run of `evolab evolve`: 60 generations with Claude Sonnet as the mutator, 3 in
parallel, about 45 minutes, no human edits. 60 of 60 candidates were valid and 16 were new
bests. The rule fixed before looking at the holdout was to validate only the best dev candidate.

| candidate | dev F1 | holdout F1 | missed / wrong pairs (holdout) | verdict |
|---|---|---|---|---|
| brmatch 0.2 `deduplicate` | 0.99267 | 0.98703 | 834 / 138 | |
| [#62, autonomous](../../examples/evolab/round3_autonomous_best.py) | **0.99585** | **0.99226** | 376 / 208 | **accepted on holdout**, not yet in the library |

It attacks the largest error group of round 2, "same name, birth differs", with rules that use
the whole batch: a full name that appears only 2-4 times, birth dates that agree on two of
day, month and year (a day/month swap counts), surname changes with a rare shared token,
first-name typos, and mutual best name matches among people born on the same day.

It generalizes across states and elections, but some rules lean on the shape of TSE data
(each person appears at most once per election, and there are two elections), so "a name that
appears exactly twice" is a much stronger signal here than in a customer database. Before it
enters brmatch, the rules need a formulation that does not assume that shape, with their own
`Evidence`, and a re-measure on both benchmarks.

**Round 4: precision** (dev: the 18 states above; holdout: MG, RJ, AM, RO, AC 2004×2008)

`evolab evolve --focus` asked for fewer wrong links, and for rules that would hold outside TSE
data (no reliance on group sizes; expected-coincidence estimates instead). 60 generations from
the round 3 winner, Claude Sonnet. Only 3 new bests, all in the first 13 generations: the
search plateaued early. Decision rule fixed beforehand: validate the best dev candidate once,
next to the two references.

| candidate | dev F1 | holdout F1 | precision / recall (holdout) | missed / wrong (holdout) |
|---|---|---|---|---|
| brmatch 0.2 | 0.99057 | 0.97703 | 0.98913 / 0.96523 | 1,161 / 354 |
| round 3 winner | 0.99452 | 0.98313 | 0.98514 / 0.98113 | 630 / 494 |
| [round 4 #15](../../examples/evolab/round4_precision_best.py) | **0.99467** | **0.98413** | 0.98772 / 0.98056 | 649 / 407 |

It makes the round 3 "mutual best name match on the same birth date" rule stricter: no
second plausible partner, and a low expected number of chance coincidences. On the holdout it
removes 87 wrong links for 19 more missed pairs. Accepted on the holdout; not in the library yet,
for the same reason as round 3.

*Diagnostic, not used for the decision*: the same five states with **three** elections
(2004, 2008, 2012), where a person can appear three times. F1: brmatch 0.2 0.98219, round 3
0.98628, round 4 0.98618 (precision 0.99186 vs 0.98948). The evolved rules keep most of their
gain when the "appears exactly twice" shape no longer holds.

*Published benchmark* (2020×2024, the 23 states outside the original dev, `benchmarks/tse.py`;
not used for any decision): brmatch 0.2 F1 0.9739 (8,797 missed / 371 wrong), round 3 0.9753
(8,038 / 689), round 4 0.9756 (8,051 / 564). The gain is real but much smaller there than on the
holdouts (+0.0017 vs +0.005 to +0.007): most pairs brmatch misses in 2020×2024 differ in both name
and birth date, which none of the evolved rules address.

*Data fix found in this round*: up to 2004, `SQ_CANDIDATO` restarts in every municipality, and
`prepare.py` dropped repeated values as second-round rows, which discarded most of the 2004
records (98% in MG). The first holdout run of this round was therefore meaningless; it was discarded, the
key became (`SQ_CANDIDATO`, voter registration), and the holdout was rebuilt and run once. The
same bug dropped 47 of 557,000 dev records and 37 of 207,000 records of the round 3 holdout,
too few to change any earlier conclusion.

The 170 "wrong: same name, same birth" pairs on this holdout are probably ground-truth noise
(the same person under two voter registrations): every candidate gets them.

**Round 5: the evolved rules enter the library** (dev: the 23 states above; holdout: general
elections 2018×2022)

The round 3 and 4 rules were rewritten by hand as `brmatch.batch`, with one change of
substance: "a name that appears exactly twice" became "a name shared by exactly two **people**",
counting clusters instead of records. In two-election TSE data the two are the same thing; in a
customer database where someone appears ten times they are not. Every rule now emits a readable
`Evidence`, and `deduplicate(records, batch_rules=False)` turns them off.

Development, on dev data only: the first port scored 0.99141. The weakest rule (identical name,
birth date agreeing in a single part) had 198 right and 99 wrong links; requiring a rare name for
it in every case (the bound round 4 already used for 3-word names) gave 0.99161 and was kept.
Dropping the "rare name, nearby birth year" variant (47 right, 25 wrong) gave 0.99155, so it stayed.

Decision rule fixed before the holdout run: release brmatch 0.3 if its holdout F1 is strictly
higher than brmatch 0.2's; guards on development data: the synthetic benchmark does not drop,
and the four-election set below is not worse than 0.2.

| method | dev F1 (23 states) | four elections | three elections | **holdout F1** | missed / wrong (holdout) |
|---|---|---|---|---|---|
| brmatch 0.2 | 0.98723 | 0.99250 | 0.98219 | 0.99687 | 40 / 3 |
| round 4 #15 (reference) | **0.99206** | 0.99437 | 0.98618 | **0.99840** | 13 / 9 |
| **brmatch 0.3** | 0.99161 | **0.99624** | **0.98821** | 0.99797 | 11 / 17 |

- *four elections*: SE, AL, PB with 2012, 2016, 2020 and 2024, where one person can appear four
  times; *three elections*: MG, RJ, AM, RO, AC with 2004, 2008 and 2012. Both are development data.
- **Verdict: accepted.** On the holdout brmatch 0.3 recovers 29 of the 40 pairs 0.2 missed, for 14
  more wrong links. The general elections are much cleaner than the municipal ones (0.2 already
  scores 0.997), so the holdout is small evidence: 6,882 true pairs.
- The round 4 candidate stays slightly ahead on two-election data (dev and holdout), as expected:
  it uses the "appears exactly twice" shape. Where that shape breaks (three and four elections),
  the library version is ahead, which is the point of the rewrite.
- The synthetic benchmark did not move (0.997 / 0.979).
- *Harness bug found in this round*: the measuring script ran Python with `-I`, which ignores
  `PYTHONPATH`, so the first holdout run scored the new library three times and showed a tie.
  The two references were re-run against a frozen copy of 0.2; the brmatch 0.3 number did not
  change and no rule was touched in between.
- *Published benchmark* (2020×2024, 23 states, not used for the decision): brmatch 0.3 F1
  0.9751 (8,045 missed / 728 wrong), against 0.9739 (8,797 / 371) for 0.2 and 0.9756 (8,051 / 564)
  for the round 4 candidate. Same recall as the evolved rules, a little less precision.

**Round 6: Opus or Sonnet?** (dev: the 50 instances above; holdout: general elections 2010×2014)

Two `evolab evolve` runs, identical except the model, both starting from brmatch 0.3 with the same
focus (pairs whose name *and* birth date both differ slightly, with rules that count people and use
expected chance coincidences): 60 generations, 3 workers, a 3-hour cap. A: Claude Opus 5.5 with
effort high. B: Claude Sonnet. Decision rule fixed beforehand: validate once the best dev candidate
of each run, next to brmatch 0.3; a candidate is accepted if it beats 0.3 on the holdout.

| | dev F1 | holdout F1 | generations (valid) | new bests | s / generation | best candidate |
|---|---|---|---|---|---|---|
| brmatch 0.3 | 0.99192 | 0.99382 | | | | library |
| [Opus 5.5 high](../../examples/evolab/round6_opus_best.py) | **0.99238** | **0.99531** | 54 (28) | 7 | 609 | 821 lines |
| [Sonnet](../../examples/evolab/round6_sonnet_best.py) | 0.99229 | 0.99523 | 60 (50) | 9 | 448 | 168 lines |

- **Verdict: both accepted** (precision / recall on the holdout: 0.99605 / 0.99458 for Opus,
  0.99670 / 0.99376 for Sonnet, 0.99686 / 0.99080 for 0.3). Both raise recall, at a small cost in
  precision. Neither enters the library as is: they will be reviewed and rewritten, as in round 5.
- **Opus vs Sonnet**: a tie in quality (0.00008 apart on the holdout), not in cost. Opus wrote
  heavier rules: half of its candidates exceeded the time limit or crashed, each generation took
  36% longer, and its best candidate is five times longer. One run per model is one sample, so this
  is a hint, not a law; on this problem, a stronger mutator did not buy a better rule.
- *Harness bug found in this round*: a note containing "→" crashed the Sonnet run after 41
  generations on a Windows console. Fixed in evolab 0.3.1; the run resumed from its archive with
  the remaining 19 generations and 55 minutes.

**Round 7: the date-slip rules enter the library** (dev: the 50 instances above plus the 27 of
2010×2014, 77 in all; holdout: municipal 2000×2004 in SP, AP and RR, general 2002×2006 in all 27
units, election pairs never used before)

The round 6 winners were read, and their shared idea was rewritten by hand in `brmatch.batch`:
two people (clusters, not records) whose birth dates differ by one typing slip (one digit, two
neighbouring digits swapped, or day and month swapped) and whose names are close, grouped by the
same first and last name, by how those names sound, by first-name sound and birth year, or by a
rare name part and part of the birth date, with the expected chance coincidences of the candidates
(`date_slip`). A second rule links close names with the same last name and birth date
(`same_last_name_and_birth`). Each link says which group it came from and why. The thresholds are
the evolved ones; nothing was tuned after the first dev run. Decision rule, written before the
holdout run: validate once brmatch 0.4, brmatch 0.3.0 (from PyPI, in its own environment) and the
two round 6 candidates; adopt 0.4 if it beats 0.3.

| | dev F1 | holdout F1 | holdout precision / recall |
|---|---|---|---|
| brmatch 0.3 | 0.99200 | 0.98266 | 0.98295 / 0.98238 |
| **brmatch 0.4** | **0.99239** | **0.98300** | 0.98262 / 0.98338 |
| round 6 Opus #55 | | invalid | over the 120 s limit on SP 2000×2004 (139 s) |
| round 6 Sonnet #44 | | invalid | over the 120 s limit on SP 2000×2004 (125 s) |

- **Verdict: brmatch 0.4 accepted.** On the holdout it recovers 31 more pairs (most of them "name
  differs, birth differs") for 11 more wrong links. A small gain, but on election pairs no rule had
  ever seen.
- The two evolved originals did not finish SP 2000×2004 (141,000 records) within the time limit,
  while the rewrite did. The machine was also running another evolab loop at the time, so their
  timings are an upper bound; they were not re-run, so as not to use the holdout twice.
- *Published benchmark* (2020×2024, 23 states, not used for the decision): F1 0.9752 (7,999 missed
  / 759 wrong) against 0.9751 (8,045 / 728) for 0.3. Synthetic benchmark: F1 unchanged (0.997 /
  0.979).

**Round 8: Claude Opus 5.6** (dev: 107 instances; holdout: municipal 2000×2004 in RS, PE, GO, MT, PB)

40 generations with effort high, 2 at a time, about 80 minutes, starting from brmatch 0.4. The
evaluator now scores several states at once and counts CPU time, so a candidate takes about 2 minutes
instead of 7 and a busy machine cannot fail it.

| | dev F1 | holdout F1 | missed / wrong on the holdout |
|---|---|---|---|
| brmatch 0.4 | 0.99075 | 0.97811 | 685 / 588 |
| [Opus 5.6, #39](../../examples/evolab/round8_opus_best.py) | **0.99225** | **0.97991** | **592 / 578** |

- **Verdict: accepted.** It finds more pairs *and* makes fewer wrong links.
- Its first three candidates failed on a bug of brmatch itself: `phonetic("H")` crashed. Fixed in 0.4.1;
  the three were scored again, and one of them led the run for a while.

**Round 9: one model instead of two rules** (holdout: municipal 2000×2004 in BA, PR, CE, SC, PA)

#39 is one idea: how many *other* people would match this well by chance, estimated from word and date
frequencies, corrected by the people who really carry those words, and compared with how often
somebody in the batch has that many records. Turning its parts off one at a time (on 65 dev files)
showed that the correction matters most (67 fewer wrong links), then the comparison with the batch
(16) and telling siblings apart (6). Joined spellings, name suffixes, one-off first names, partly equal
dates and the last pass changed almost nothing. The core became `brmatch.coincidence`, and it made both
rules added in 0.4 (`date_slip`, `same_last_name_and_birth`) redundant, so they are gone.

| | holdout F1 | precision / recall | missed / wrong |
|---|---|---|---|
| brmatch 0.4.1 | 0.97489 | 0.97715 / 0.97264 | 1,037 / 862 |
| **brmatch 0.5** | **0.97620** | 0.97734 / 0.97507 | 945 / 857 |
| #39 (reference) | 0.97738 | 0.97949 / 0.97528 | 937 / 774 |

- **Verdict: brmatch 0.5 accepted.** The rule was written before the run: 0.5 has to beat 0.4.1.
- #39 is still ahead, mostly because it also *splits* suspicious groups of three or more records, which
  the library does not do. That part looked useless on the dev files and was worth about 80 wrong
  links here: the next thing to try.
- *Published benchmark* (2020×2024, 23 states, not used for the decision): F1 0.9753 (7,912 missed / 800
  wrong) against 0.9752 (7,999 / 759) for 0.4. Synthetic benchmark: 0.997 / 0.981 (was 0.997 / 0.979).
- A known limit: twins with names one letter apart ("Josiane" and "Josilane") look like a typo.

## Ideas

- **Name frequency** (tried, see above): it helps on dev but did not transfer. Combine it with
  something else, or calibrate it per state instead of with a fixed threshold.
- **Surname changes** (partly solved, see round 2): only when the given names have 3+ tokens.
- **Same name, different birth date** was the largest group of missed pairs; round 3 cut it
  from 337 to 131 on its holdout. The largest group left is "name differs, birth differs" (184).
- **Wrong links grew** in round 3 (138 to 208 on the holdout), mostly "name differs, same birth":
  a precision-focused round is the natural next step.
- **Clustering**: union-find chains errors. Check that a new link agrees with the rest of the cluster.
