# Proposal: kinopt-vis reads bundle 1.1

For the owner and kinopt-vis. Nothing in kinopt-vis was changed. The contract is
[`contracts/kinopt/1.1`](https://github.com/bibymaths/KinOpt/tree/main/contracts/kinopt/1.1); the fields are described
under [Run bundle](../bundle.md).

## What breaks without a change

Nothing stops it from opening: kinopt-vis checks a newer minor against its 1.0 schema with the version replaced, and a 1.1
manifest passes that schema (checked with KinOpt's own validator, not in kinopt-vis itself). It shows its "newer than this
viewer knows" notice and ignores the new parts.

What changes for the user is the names: `protein`, `kinase`, `entity` and the labels built from them now hold UniProt
accessions, so plots show `P04637` where they showed `TP53`. Licence limits are not shown at all.

## Proposed changes

1. **Know 1.1.** Vendor its schema and check 1.0 and 1.1 each against its own `tables.json`; ignore unknown columns, tables and manifest fields.
2. **Names.** Show `gene` and `kinase_gene`, with the accession or `site_id` in the tooltip and in exports. Join and filter
   on the ids only, because two proteins can share a symbol. Where the symbol is null, show the accession.
3. **Times.** Read the tables' `time` (minutes) and place points at their real spacing. Offer `time.time_unit` for the
   axis. Do not assume 14 points.
4. **Sources and licences.** A panel with `network_provenance` (sources, versions, `score_kind`, both hashes) and
   `licences`. Show a visible note for `non_commercial` and `no_redistribution`, and put the licences into exported
   figures and tables.
5. **What was not fitted.** List `identifiers.unresolved`, `values.series_without_baseline` and the table `excluded_edges`
   (phosphatase edges with sign −1). Draw those edges, if at all, unlike fitted ones and without a weight.
6. **Every start.** Show the spread of α and β over the accepted starts from `multistart_parameters` and `multistart`
   (`accepted`), next to the selected start.
7. **Signs.** Keep negative β, with `weight_signs.beta` as the explanation. Do not label them inhibition.
8. **Prior.** If `alpha_prior` is not null, say so wherever α is shown: source, strength, licence. `edge_weights` then has
   a nullable column `alpha_prior` with the prior mean.
9. **Kinases without data.** `kinase_data` lists the kinases dropped, the sites that lost one and the sites not fitted
   (also the table `dropped_kinase_edges`). Mark every α with `conditional = true` wherever it is shown or exported, with
   `kinase_data.conditional_weights` as the explanation, and list the dropped kinases next to the site.
10. **Loss.** Show `loss.type` and `loss.version` next to every objective, and do not compare objectives of bundles whose `loss` differs. A
    bundle without `loss` (1.0) has version 1: with `config.loss_type = "weighted"`, show a note that its weights may be wrong
    (KNOWN_ISSUES.md, KO1).
11. **By reference.** Inputs with `copied: false` have no `path`: show them as referenced, not as missing files.

## Tests

Build fixtures from KinOpt's invented example (`kinopt example`, then `kinopt run`) and keep one 1.0 bundle.

## Open questions for the owner

- Should kinopt-vis refuse to export from a bundle with `no_redistribution`, or only warn? Proposed: warn.
- The study viewer (phoskintime-vis) may show both; should symbols and colours be shared between the two?
