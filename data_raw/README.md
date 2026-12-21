# Cohort data (not redistributed here)

The patient-level cohort is **not** included in this repository. Download it yourself:

1. Go to <https://www.clinpgx.org/downloads> (ClinPGx, formerly PharmGKB).
2. Under **From Related Projects → International Warfarin Pharmacogenetics Consortium (IWPC)**,
   follow **IWPC Data Set** (submission `553247439`).
3. Save the file into this directory. It arrives as `PS206767-553247439.xls`.

The file the paper was built from:

| | |
|---|---|
| name | `PS206767-553247439.xls` |
| size | 5,083,136 bytes |
| SHA-256 | `34a3a302369626e8a379861ae1560aa57b2a991e9e87a28dd2b271ba62a50aae` |
| sheets | `Metadata` (90 x 5), `Subject Data` (5,701 x 68) |
| downloaded | 17 December 2026 |

Check it before building:

```bash
sha256sum data_raw/PS206767-553247439.xls
```

A different checksum is not necessarily a problem: ClinPGx re-exports the workbook from time to
time, and two exports can hold identical cell values in a different container. If the checksum
differs, build anyway and compare `results/build_audit.json` against the copy in this repository:
the build is reproducible if the subject, class and site counts match (5,528 patients kept of
5,700, 21 sites, classes 1,495 / 3,382 / 651).

The data are the supporting data of the IWPC's 2009 *New England Journal of Medicine* paper
(PMID 19228618). ClinPGx states that data under "From Related Projects" are not covered by its own
data usage agreement and that questions about usage restrictions go to the original authors.
