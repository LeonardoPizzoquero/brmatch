---
name: brmatch
description: Validate CPF/CNPJ (including alphanumeric CNPJ), normalize Brazilian phones, CEPs, dates and names, check whether two people records are the same person, and deduplicate Brazilian customer lists, using the brmatch MCP tools. Use when the user has Brazilian registration data (cadastros, clientes, pacientes) with duplicates, asks if two records are the same person, or needs to validate or format a CPF or CNPJ.
---

# Brazilian record matching with brmatch

## Validate or format a document

Call `validate_document(kind="cpf" | "cnpj", value=...)`. Report `formatted` when valid,
and `reason` when invalid. Do not guess a "corrected" number.

## Are these two records the same person?

1. Call `compare_records(record_a, record_b)`. Column names can be English or Portuguese.
2. Answer with the verdict and the evidence, for example: "Probably the same person
   (score 13): same CPF (+8), same name (+4), different phone (−0.5)."
3. If the score is within ±2 of the threshold (6), say the result is uncertain and
   suggest which field a human should check.

## Deduplicate a list

- Small lists (up to 20,000 records): call `deduplicate_records(records)`. Records with the
  same cluster id are the same person. Summarize how many people and duplicates there are,
  and show a few example clusters. Each link has a `rule` (`pairwise`, or a batch rule such as
  `same_name`) and the `evidence` behind it: quote it when the user asks why records were merged.
- Files: use the CLI, `brmatch dedupe file.csv --output out.csv` (add `--map name=column` for
  unusual headers).

## Privacy

Customer records are personal data under the LGPD. Process them locally. To try a
pipeline or demo something, use `generate_test_records` instead of real data.
