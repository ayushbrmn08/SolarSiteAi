# Findings: Jharkhand case study

[Back to README](../README.md) · [Input and run verification](input_validation.md)

The figures linked below are documentation copies of the generated maps and diagnostic charts from the bundled all-sky and explicit clear-sky scenarios. All-sky radiation already includes cloud effects; only explicit clear-sky mode applies the ERA5 transmission factor. Figures are theoretical screening outputs using the supplied datasets and assumptions, not measured electricity production or confirmed developable land. The runtime `outputs/` directory remains Git-ignored.

## Energy and eligibility

| Figure | Default all-sky | Explicit clear-sky |
|---|---|---|
| Decision map | [View](images/decision_map.png) | [View](images/clear_sky/decision_map.png) |
| Effective annual radiation | [View](images/effective_radiation_map.png) | [View](images/clear_sky/effective_radiation_map.png) |
| Annual PV energy potential | [View](images/energy_map.png) | [View](images/clear_sky/energy_map.png) |
| Suitability percentile | [View](images/suitability_map.png) | [View](images/clear_sky/suitability_map.png) |
| Normalized AHP criteria | [View](images/criteria_maps.png) | [View](images/clear_sky/criteria_maps.png) |
| Exclusion accounting and eligibility reconciliation | [View](images/reports/exclusion_chart.png) | [View](images/clear_sky/reports/exclusion_chart.png) |
| Energy calibration diagnostics (simulation references) | [View](images/reports/energy_validation.png) | [View](images/clear_sky/reports/energy_validation.png) |

## Candidate and district findings

| Figure | Default all-sky | Explicit clear-sky |
|---|---|---|
| Statewide top 15 candidates | [View](images/ranked_top15_map.png) | [View](images/clear_sky/ranked_top15_map.png) |
| Best candidate in each represented district | [View](images/district_best_candidates_map.png) | [View](images/clear_sky/district_best_candidates_map.png) |
| District-level aggregation | [View](images/reports/district_summary.png) | [View](images/clear_sky/reports/district_summary.png) |

## Cloud diagnostics

| Figure | Default all-sky | Explicit clear-sky |
|---|---|---|
| Historical cloud frequency | [View](images/cloud_frequency_map.png) | [View](images/clear_sky/cloud_frequency_map.png) |
| ERA5 cloud transmission factor | — | [View](images/clear_sky/cloud_transmission_map.png) |
| ERA5 radiation lost to clouds | — | [View](images/clear_sky/cloud_radiation_loss_map.png) |

## District eligibility atlas

[District-wise eligible land](district_eligibility.md) includes an overview plus a separate zoomed map for each of the 24 represented districts, with eligible and retained candidate cells distinguished in both radiation modes. The individual maps also show main-road raster cells and actual GeoNames populated places with selected labels; see the linked district tables for accessibility statistics.

| Figure | Default all-sky | Explicit clear-sky |
|---|---|---|
| District eligibility atlas | [View](images/district_eligibility/district_eligibility_atlas.png) | [View](images/clear_sky/district_eligibility/district_eligibility_atlas.png) |

## Index findings

| Figure | Default all-sky | Explicit clear-sky |
|---|---|---|
| Standard indices and utility overview | [View](images/indices_overview.png) | [View](images/clear_sky/indices/indices_overview.png) |
| Solar potential index | [View](images/indices/solar_potential_index.png) | [View](images/clear_sky/indices/solar_potential_index.png) |
| Economic feasibility index | [View](images/indices/economic_feasibility_index.png) | [View](images/clear_sky/indices/economic_feasibility_index.png) |
| Environmental and risk index | [View](images/indices/environmental_risk_index.png) | [View](images/clear_sky/indices/environmental_risk_index.png) |
| Utility-scale composite | [View](images/indices/usecase_utility_index.png) | [View](images/clear_sky/indices/usecase_utility_index.png) |
| Utility-scale priority areas | [View](images/indices/usecase_utility_priority_areas.png) | [View](images/clear_sky/indices/usecase_utility_priority_areas.png) |
| Distributed solar composite | [View](images/indices/usecase_distributed_index.png) | [View](images/clear_sky/indices/usecase_distributed_index.png) |
| Distributed solar priority areas | [View](images/indices/usecase_distributed_priority_areas.png) | [View](images/clear_sky/indices/usecase_distributed_priority_areas.png) |
| Off-grid solar composite | [View](images/indices/usecase_offgrid_index.png) | [View](images/clear_sky/indices/usecase_offgrid_index.png) |
| Off-grid solar priority areas | [View](images/indices/usecase_offgrid_priority_areas.png) | [View](images/clear_sky/indices/usecase_offgrid_priority_areas.png) |

## Interpretation

- The district shortlist map uses consecutive shortlist numbers. The table preserves the original statewide combined rank of each site.
- Cloud-frequency diagnostics do not alter all-sky energy estimates. Cloud transmission and radiation loss are defined only for explicit clear-sky reconstruction. The transmission map uses a local colour scale (0.779–0.840 for the supplied run); factor values are unchanged.
- The index module uses independent eligibility rules and the top 10% of eligible cells per use case, not the main pipeline’s candidate selections. The rooftop-related index is a 1 km built-up-cell screening proxy, not a building-level rooftop assessment.
- Calibration charts compare the energy model with the supplied simulation reference attributed to PVGIS, not observed meter readings.

## Reproduce the figures

```bash
python run_pipeline.py --tables
python run_pipeline.py --tables --radiation-mode clear_sky
python run_indices.py --use all --tables
python run_indices.py --use all --tables --radiation-mode clear_sky
```
