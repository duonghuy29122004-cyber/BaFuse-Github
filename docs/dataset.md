# Dataset

The Oxford Path Dependent Battery Degradation datasets provide the source measurements. Download each part and its Guide from the archive. Retain the part/group hierarchy and original filenames. For local use, place the archives beneath `data/raw/oxford/part1`, `part2` and `part3`, or supply the authorized data root explicitly.

- Part 1, DOI [10.5287/bodleian:v0ervBv6p](https://doi.org/10.5287/bodleian:v0ervBv6p).
- Part 2, DOI [10.5287/bodleian:2zvyknyRg](https://doi.org/10.5287/bodleian:2zvyknyRg).
- [Part 3 archive record](https://ora.ox.ac.uk/objects/uuid%3A78f66fa8-deb9-468a-86f3-63983a7391a9).

| Split | Observations | Cells | Source |
|---|---:|---:|---|
| Train | 99 | 9 | Parts 1?2 |
| Validation | 40 | 3 | Parts 1?2 |
| External | 74 | 12 | Part 3 |

Preparation resolves file, cell, RPT and BoL against the Guide before extracting Step 4 and Step 10. Parts 1?2 Groups 1?4 retain their physical identity across parts. Part 3 uses same-cell BoL from Part 3. Only the Accepted cohort is evaluated. One frozen exception applies to a documented zero-current source row in G10-Cell2 RPT10.

`data/manifests/` contains the accepted split inventory and freeze checksums. Full raw measurements, frozen arrays, per-observation predictions and half-cell references are external to this publication checkout.
