# Incoming CGOLS cost measurements

One JSON file per finished run or benchmark, written by
`python ../cgols_cost_calc.py record ...` (see the `cgols-cost-record` skill in
`.claude/skills/`). Do not write these by hand and do not edit `../cgols_cost_table.json`
directly.

`python ../cgols_cost_calc.py ingest` shows what each record would change in the table;
`ingest --apply` updates the table, rebuilds `COST_TABLE.md` and the HTML calculator, and
moves the applied records to `ingested/`. Crashed or partial runs are reported but never
applied automatically.
