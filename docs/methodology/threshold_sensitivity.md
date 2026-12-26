# Threshold sensitivity on the supplied Jharkhand grid

This comparison uses the actual bundled 1 km analysis rasters and the same Stage 1 OR mask and Stage 2 independent hard-cutoff functions as the main pipeline. The analysis is conditional on the supplied data and their documented provenance limitations. No new observations were created. All settings except those shown were held fixed. Results below are in km² because each supplied cell covers 1 km².

## All-sky mode: comparative screening scenarios

| Scenario | Maximum slope (°) | Maximum grid distance (km) | Maximum NDVI | Stage 1 usable | Stage 2 eligible |
|---|---:|---:|---:|---:|---:|
| Previous default | 5 | 30 | 0.60 | 6,742 | 6,708 |
| Slope only | 8 | 30 | 0.60 | 6,771 | 6,735 |
| Slope only | 10 | 30 | 0.60 | 6,775 | 6,738 |
| Grid only | 5 | 35 | 0.60 | 6,742 | 6,726 |
| Grid only | 5 | 40 | 0.60 | 6,742 | 6,733 |
| NDVI only | 5 | 30 | 0.65 | 6,742 | 6,713 |
| Smaller combined change | 8 | 35 | 0.65 | 6,771 | 6,760 |
| **Updated default** | **10** | **40** | **0.65** | **6,775** | **6,771** |

The updated settings add 33 km² to the Stage 1 usable area and 63 km² to the Stage 2 eligible area (+0.94% relative to the previous eligible area). Four Stage 1 usable cells still fail the maximum grid-distance cutoff; no other independent Stage 2 cutoff removes an additional cell in the supplied case study.

The 10° slope value is a scenario choice within the range discussed in reference M2; grid distance and NDVI are project-specific screening parameters. These thresholds do not certify constructability, grid connection feasibility, vegetation impacts or legal permissions. The original flood-risk raster definition remains unverified, so the flood cutoff was not relaxed. Water, forest, cropland, built-up land and protected areas remain excluded. Slope, grid distance and NDVI continue to affect relative AHP scores after eligibility filtering. Land use, AHP judgments, energy constants, cloud correction and candidate selection settings are otherwise unchanged.

The existing exclusion rules, particularly land cover, explain why moderate threshold changes give only a modest area increase. As a diagnostic comparison, allowing all cropland with the previous numerical thresholds would yield 39,497 km² of Stage 1 usable land and 39,299 km² eligible. This is **not** the implemented setting or a recommendation: the land-cover data do not distinguish agricultural productivity, land tenure, agrivoltaic feasibility or legal conversion constraints. A separate agricultural scenario would require additional verified input data and screening criteria.

## Regenerated candidate outputs

Both radiation modes were rerun at the time of the threshold update; candidate grouping is recalculated rather than reusing the original candidate map. With the top-decile candidate rule unchanged, all-sky candidate area rises from 671 to 678 km² (451 to 449 contiguous sites). Fewer groups do not mean less area: the candidate set and its connected patches change when relative scores are recomputed. The explicit clear-sky reconstruction mode yields 448 groups covering 678 km². These historical figures use the earlier top-decile selection and 50 MWp minimum, with no expansion. The current default uses the same Stage 1 and Stage 2 thresholds but a different Stage 3 scenario (45% seeds, constrained growth, 200 MWp minimum); see the README for its regenerated case study. These are theoretical screening results, not confirmed sites.

To reproduce, run `python run_pipeline.py --tables` and `python run_pipeline.py --tables --radiation-mode clear_sky` from the project root. To reproduce the previous strict configuration, set `max_slope_deg=5.0`, `max_dist_grid_km=30.0` and `max_ndvi=0.60` in `config.py` before re-running; the standalone index-generator presets have their own unchanged thresholds.
