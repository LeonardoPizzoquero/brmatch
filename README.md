# brmatch

[![ci](https://github.com/LeonardoPizzoquero/brmatch/actions/workflows/ci.yml/badge.svg)](https://github.com/LeonardoPizzoquero/brmatch/actions/workflows/ci.yml)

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

## Results

Pairwise precision, recall and F1, mean over 3 seeds of 3,000 people (~4,800
records each). Reproduce with `brmatch benchmark`.

| method | profile | precision | recall | F1 |
|---|---|---|---|---|
| exact name | standard | 0.621 | 0.606 | 0.612 |
| exact CPF | standard | 1.000 | 0.636 | 0.778 |
| **brmatch** | standard | 1.000 | 0.993 | **0.997** |
| exact name | shifted | 0.548 | 0.393 | 0.457 |
| exact CPF | shifted | 1.000 | 0.383 | 0.553 |
| **brmatch** | shifted | 1.000 | 0.959 | **0.979** |

**Read these numbers with care.** The data is synthetic, and the generator
and the matcher were written by the same people. The benchmark shows that
brmatch handles the corruption types it models, and how much better it does
than the usual "match on CPF" approach. It is not a measurement on real
customer data. The `shifted` profile has more errors, plus nicknames ("Zé")
and married-name changes that brmatch does not model yet. That is where the
remaining recall goes. Contributions of real-world error patterns are very
welcome.

Speed: about 1 s for 5,000 records and 25 s for 48,000 records on a laptop (pure Python).

## Install

```bash
pip install "brmatch[mcp] @ git+https://github.com/LeonardoPizzoquero/brmatch"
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
| `deduplicate_records(records)` | cluster ids, number of people, links with scores |
| `generate_test_records(entities, ...)` | fictional records with known duplicates |

## How matching works

1. **Normalize** each record: name tokens and phonetic keys, CPF digits and validity,
   ISO birth date, phone as area code plus last 8 digits, e-mail, CEP, house number, street.
2. **Block**: only records that share a key are compared: CPF, phone, e-mail, phonetic
   first+last name, phonetic first name+birth year, or CEP+number. Very common keys are skipped.
3. **Score** each pair by adding evidence. Two different valid CPFs: −10. Same CPF: +8.
   Same name: +4. Same birth date: +3. Swapped day/month: +1.5. Different first name: −6. And so on.
4. **Link** pairs scoring at least 6 (`--threshold`), and merge the links into clusters.

## Limitations

- People records only (no companies yet), Portuguese names, Brazilian formats.
- No nickname dictionary or married-name modelling yet (see results).
- Linking is transitive. A wrong link can merge two clusters.
- The synthetic CEP ranges and city lists are plausible, not a postal database.

## Contributing

See [AGENTS.md](AGENTS.md) for setup, checks and conventions. It applies to humans too.

## License

MIT
