# brmatch

[![ci](https://github.com/LeonardoPizzoquero/brmatch/actions/workflows/ci.yml/badge.svg)](https://github.com/LeonardoPizzoquero/brmatch/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/brmatch)](https://pypi.org/project/brmatch/)

**Find the same person across messy Brazilian records, and explain why.**

[Português](README.pt-BR.md)

Every Brazilian company has the same customer three times: "Maria Aparecida
da Silva" with a formatted CPF, "MARIA A. SILVA" without one, and "SILVA,
Maria" with the birth date in another format and a phone without the ninth
digit. Generic deduplication tools don't know CPF check digits, Portuguese
name particles, "R." vs "Rua", or that "Thiago" and "Tiago" are the same name.

brmatch does, with no dependencies:

- **Documents**: CPF and CNPJ validation and formatting, including the
  **alphanumeric CNPJ** introduced in 2026 (`12.ABC.345/01DE-35`).
- **Normalization**: phones to E.164 (with or without `+55`, DDD in
  parentheses, old 8-digit mobiles), CEP, dates (`31/12/1990`, ISO, compact),
  e-mails, street types and abbreviations.
- **Names**: particles (da, dos), suffixes (Filho, Júnior), "SURNAME, Given"
  order, initials ("Maria A."), and a **Portuguese phonetic key**
  (Luiz/Luís, Thiago/Tiago, Sousa/Souza) that keeps Maria and Mario apart.
- **Deduplication**: blocking, additive field-by-field evidence, and clusters.
  Every link comes with an **explanation** of which fields agreed or disagreed.
- **Synthetic data**: realistic fictional people with known duplicates and
  hard negatives (common names, households, shared family e-mails), to test a
  pipeline without touching personal data (LGPD).

It ships as a library, a CLI and an MCP server for AI agents.

## Results on real data: TSE candidates

The real test. Candidates of the 2020 and 2024 municipal elections, from the
TSE open data portal. The same person often runs in both, and the job is to link
them using **only the full name and the birth date**: the 2024 files no
longer publish the CPF, and e-mails are withheld. The voter registration number
(título eleitoral) is the ground truth and is never shown to the matcher.

Protocol: rules were developed on 3 states (SE, AL, PB). The remaining
**23 states** were run **once**, at the end, as the test set. Reproduce with
`python benchmarks/tse.py --download` (downloads about 165 MB; the data is
public but personal, so it stays on your machine).

**Test set: 23 states, 973,416 candidacies, 801,653 people, 180,044 true pairs**

| method | precision | recall | F1 | missed pairs | wrong pairs |
|---|---|---|---|---|---|
| exact name | 0.671 | 0.928 | 0.779 | 12,933 | 81,981 |
| exact name + birth date | 1.000 | 0.916 | 0.956 | 15,189 | 58 |
| brmatch 0.1 | 0.998 | 0.950 | 0.973 | 9,075 | 311 |
| brmatch 0.2 | 0.998 | 0.951 | 0.974 | 8,797 | 371 |
| brmatch 0.3 | 0.996 | 0.955 | 0.975 | 8,045 | 728 |
| brmatch 0.4 | 0.996 | 0.956 | 0.975 | 7,999 | 759 |
| **brmatch 0.5** | 0.995 | 0.956 | **0.975** | 7,912 | 800 |

brmatch 0.2 adds the surname-change rule found with evolab (see below). It was accepted on a
different holdout (other states, 2012 x 2016) and only re-measured here, not tuned. brmatch 0.3
adds the batch rules evolved in rounds 3 and 4, rewritten to count people instead of records;
they were accepted on another holdout (general elections 2018 x 2022) and only re-measured here.
They recover 752 more pairs for 357 more wrong ones. brmatch 0.4 adds the date-slip rules of round
6 (close names whose birth dates differ by one typing slip); on this table they barely move the
score (46 more pairs, 31 more wrong ones), and their real test was a fresh holdout (see below).
brmatch 0.5 replaces them with one model of chance coincidences, again with little effect on this
table (87 more pairs, 41 more wrong ones) and a clearer gain on fresh holdouts.

On the development states brmatch 0.1 reached F1 0.9945 (vs 0.977 for exact name +
birth date). The drop to 0.973 on the test states is the honest generalization
gap, and the reason for keeping a held-out set. Two rules came from the
development data. First, birth dates that differ in one digit are usually typos
when the names are identical: 119 of 124 such pairs were the same person, while
fully different dates were the same person only 17 times in 2,651. Second,
precise blocking keys (full name + birth date) are needed because coarse keys
overflow in large states.

## Results on synthetic data

Pairwise precision, recall and F1, mean over 3 seeds of 3,000 people (~4,800
records each). Reproduce with `brmatch benchmark`. These records come with
CPFs, phones, e-mails and addresses, which the TSE data does not have.

| method | profile | precision | recall | F1 |
|---|---|---|---|---|
| exact name | standard | 0.621 | 0.606 | 0.612 |
| exact CPF | standard | 1.000 | 0.636 | 0.778 |
| **brmatch** | standard | 1.000 | 0.993 | **0.997** |
| exact name | shifted | 0.548 | 0.393 | 0.457 |
| exact CPF | shifted | 1.000 | 0.383 | 0.553 |
| **brmatch** | shifted | 0.999 | 0.959 | **0.979** |

**Read these with care.** The generator and the matcher were written by the
same people, so near-perfect scores here mostly show that brmatch handles the
corruptions it models. The real-data table above is the one to trust.

Speed: about 1 s for 5,000 records and 5 minutes for the 973,000 TSE records
on a laptop (pure Python).

## Improve it with AI agents

`evolab/tse-candidates/` is an [evolab](https://github.com/LeonardoPizzoquero/evolab) problem
built on this benchmark. An agent writes `resolve(records)`, is scored on development states,
and a human validates on a hidden holdout made of other states and other elections. The
first attempt, a name-rarity rule, won on dev and **lost on the holdout**, so it was not merged.
The second, a given-names rule for surname changes, **won on a fresh holdout** (2012 x 2016)
and is part of brmatch 0.2. The third round ran **autonomously** (`evolab evolve`, 60
generations): its best candidate raised the holdout F1 from 0.987 to **0.992** (2008 x 2012),
recovering 458 pairs for 70 new wrong links. A fourth, precision-focused round
(`evolab evolve --focus`) won again on a fresh 2004 x 2008 holdout, cutting 87 wrong links. On the
2020 x 2024 table above the two rounds add less (F1 0.9739 to 0.9756). Their rules leaned on the
shape of TSE data (a name that appears exactly twice), so round 5 rewrote them by hand as
`brmatch.batch`, counting people instead of records, and accepted them on the general elections of
2018 x 2022: brmatch 0.3. Where a person appears three or four times, the rewrite beats the evolved
original. Round 6 compared Opus and Sonnet as the mutating agent (a tie in quality); round 7
rewrote their date-slip rules in `brmatch.batch` and accepted them on election pairs never used
before (municipal 2000 x 2004 in SP, AP and RR, general 2002 x 2006): F1 0.98266 to 0.98300,
brmatch 0.4. In round 8, Claude Opus 5.6 found a single model that explains those rules: how many other
people would match this well by chance. Its core is `brmatch.coincidence` in brmatch 0.5, accepted on
five states never used before (F1 0.97489 to 0.97620). The details are in the [problem README](evolab/tse-candidates/README.md).

## Install

```bash
pip install "brmatch[mcp]"   # or just: pip install brmatch
```

## CLI

```bash
brmatch validate cnpj 12ABC34501DE35          # valid: 12.ABC.345/01DE-35
brmatch generate --entities 1000 --output people.csv
brmatch dedupe people.csv --output people_deduplicated.csv
brmatch evaluate people_deduplicated.csv --truth entity_id
brmatch benchmark
```

`dedupe` reads CSVs separated by `,` or `;` and recognizes common English and
Portuguese headers (`nome`, `data_nascimento`, `telefone`, `logradouro`,
`bairro`, `cep`...). For anything else, use `--map name=cliente`. It adds a
`cluster_id` column: records with the same `cluster_id` are the same person.

## Python

```python
from brmatch import compare, deduplicate, validate

validate("cpf", "529.982.247-25").formatted  # '529.982.247-25'

result = compare(
    {"nome": "Maria Aparecida da Silva", "cpf": "529.982.247-25", "nascimento": "12/03/1985"},
    {"name": "MARIA A. SILVA", "cpf": "52998224725", "birth_date": "1985-03-12"},
)
result.match  # True
result.evidence  # [Evidence(field='cpf', outcome='equal', points=8.0), ...]

clusters = deduplicate(records).clusters  # one cluster id per record
```

## For AI agents (MCP)

```bash
claude mcp add brmatch -- brmatch mcp
```

| Tool | What it does |
|---|---|
| `validate_document(kind, value)` | CPF/CNPJ validation, normalization and formatting |
| `normalize_record(record)` | canonical name, CPF, ISO date, E.164 phone, e-mail, street, CEP |
| `compare_records(a, b)` | same person? Score plus per-field evidence |
| `deduplicate_records(records)` | cluster ids, number of people, links with score, rule and evidence |
| `generate_test_records(entities, ...)` | fictional records with known duplicates |

## How matching works

1. **Normalize** each record: name tokens and phonetic keys, CPF digits and validity,
   ISO birth date, phone as area code plus last 8 digits, e-mail, CEP, house number, street.
2. **Block**: only records that share a key are compared: CPF, phone, e-mail, phonetic
   first+last name, phonetic first name+birth year, or CEP+number. Very common keys are skipped.
3. **Score** each pair by adding evidence. Two different valid CPFs: −10. Same CPF: +8.
   Same name: +4. Same birth date: +3. Swapped day/month: +1.5. Different first name: −6. And so on.
4. **Surname changes** (batch only): same two given names and same birth date are accepted
   when that combination is so rare in the batch that fewer than 0.001 people are expected to
   share it by chance. `compare` (a single pair) cannot see the batch, so it never applies this rule.
5. **Link** pairs scoring at least 6 (`--threshold`), and merge the links into clusters.
6. **Batch rules** (`brmatch.batch`, since 0.3): after clustering, link two people when the
   evidence they share is too unlikely by chance and unambiguous: an identical name with a birth
   date that agrees in 2 of 3 parts, a rare identical name with a nearby date, a surname partly
   changed, a first-name typo, or each other's only close name match on the same birth date.
   "Unambiguous" counts **people** (clusters), not records, so a customer who appears ten times
   counts once. Every link says which rule made it (`link.rule`) and why (`link.evidence`).
   Turn them off with `deduplicate(records, batch_rules=False)`.

## Limitations

- People records only (no companies yet), Portuguese names, Brazilian formats.
- No nickname dictionary. Surname changes are linked only for rare given names with the same
  birth date; otherwise they are left unlinked on purpose: precision first.
- Linking is transitive. A wrong link can merge two clusters.
- The synthetic CEP ranges and city lists are plausible, not a postal database.

## Contributing

See [AGENTS.md](AGENTS.md) for setup, checks and conventions. It applies to humans too.

## License

MIT
