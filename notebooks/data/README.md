# KinOpt toy local dataset

This directory contains a tiny synthetic phosphorylation dataset for the KinOpt tutorial notebooks.

## Files

- `toy_input1_hgnc.csv`: HGNC-style phosphorylation time series with columns `GeneID`, `Psite`, and one column per time, named by the time in minutes (`0` to `960`). It includes four substrate phosphosite rows and five kinase phosphosite rows.
- `toy_input2_interactions.csv`: kinase-substrate relationships with columns `GeneID`, `Psite`, and `Kinase`. The `Kinase` column lists the kinases in braces, for example `{MAPK1,MAPK3}`. This is the legacy input2 layout: the notebooks use it to show the model's tables; a run reads a ptmweave network.

## Dimensions

- 3 substrate proteins: RAF1, ELK1, JUN
- 4 substrate phosphosite rows
- 3 kinases: MAPK1, MAPK3, RPS6KA1
- 5 kinase phosphosite rows
- 14 time columns, `0` to `960` minutes (the toy data's own choice; KinOpt has no default times)

The values are deterministic, smooth, positive fold-change-like signals created from simple kinase activity curves. They are intended for education and quick CPU execution, not biological inference.
