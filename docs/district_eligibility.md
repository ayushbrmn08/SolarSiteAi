# District-wise eligible solar land

[Back to findings](findings.md) · [Back to README](../README.md)

This additional finding maps **every Stage 2 eligible raster cell** within each represented district, including cells not retained by Stage 3. It does not rerun suitability within districts, change exclusion or candidate settings, or adjust any statewide rank.

![District eligibility atlas, all-sky](images/district_eligibility/district_eligibility_atlas.png)

**Default all-sky result:** 6,732 km² of eligible land is mapped within the 24 district footprints, including 975 km² of retained candidate land. A further 39 km² of eligible land (including 1 km² retained) occurs in the boundary-overlay remainder. The total therefore reconciles to the existing statewide 6,771 km² eligible and 976 km² retained. Seven districts contain eligible cells but no retained candidate footprint: Dumka, Godda, Pakur, Pashchimi Singhbhum, Purbi Singhbhum, Sahibganj and Simdega.

[View the explicit clear-sky atlas](images/clear_sky/district_eligibility/district_eligibility_atlas.png). Stage 2 eligibility is identical in this supplied-data scenario; retained footprints differ in the two radiation modes.

## Individual district maps and findings

The map units are projected raster cells (1 km² in the bundled dataset). Green shows eligible cells not retained by Stage 3; orange shows eligible cells retained as part of a statewide candidate. Gray indicates Stage 1 exclusions, and purple indicates Stage 2 cutoff failures. A single green cell is not an independently validated or ranked project site.

**Roads and populated places.** Brown markers identify cells with zero distance in the supplied main-road proximity grid; they are **not** precise road centerlines. Blue dots show actual GeoNames populated-place coordinates, with selected labels prioritized by recorded population for readability. Places may lie outside the mapped district. The bundled subset contains 631 Indian records in the analysis raster's buffered bounding region, not 631 settlements within Jharkhand alone. It was prepared using the GeoNames cities1000 snapshot in geonamescache 3.0.2. The output is descriptive: the road-grid distance is not a road-network travel distance, and the nearest place is the nearest supplied point in the projected CRS, not a verified logistics hub. See [D12 and D15](references/sources.md).

| District | Eligible (km²) | Share of mapped district | Not retained (km²) | Retained (km²) | All-sky map | Clear-sky map |
|---|---:|---:|---:|---:|---|---|
| Bokaro | 411 | 14.4% | 303 | 108 | [Map](images/district_eligibility/individual/18-bokaro.png) | [Map](images/clear_sky/district_eligibility/individual/18-bokaro.png) |
| Chatra | 266 | 7.0% | 194 | 72 | [Map](images/district_eligibility/individual/08-chatra.png) | [Map](images/clear_sky/district_eligibility/individual/08-chatra.png) |
| Deoghar | 469 | 20.3% | 429 | 40 | [Map](images/district_eligibility/individual/19-deoghar.png) | [Map](images/clear_sky/district_eligibility/individual/19-deoghar.png) |
| Dhanbad | 402 | 19.0% | 304 | 98 | [Map](images/district_eligibility/individual/16-dhanbad.png) | [Map](images/clear_sky/district_eligibility/individual/16-dhanbad.png) |
| Dumka | 497 | 13.3% | 497 | 0 | [Map](images/district_eligibility/individual/17-dumka.png) | [Map](images/clear_sky/district_eligibility/individual/17-dumka.png) |
| Garhwa | 224 | 5.5% | 187 | 37 | [Map](images/district_eligibility/individual/22-garhwa.png) | [Map](images/clear_sky/district_eligibility/individual/22-garhwa.png) |
| Giridih | 840 | 16.5% | 715 | 125 | [Map](images/district_eligibility/individual/11-giridih.png) | [Map](images/clear_sky/district_eligibility/individual/11-giridih.png) |
| Godda | 231 | 10.0% | 231 | 0 | [Map](images/district_eligibility/individual/14-godda.png) | [Map](images/clear_sky/district_eligibility/individual/14-godda.png) |
| Gumla | 393 | 7.8% | 356 | 37 | [Map](images/district_eligibility/individual/20-gumla.png) | [Map](images/clear_sky/district_eligibility/individual/20-gumla.png) |
| Hazaribagh | 346 | 8.4% | 268 | 78 | [Map](images/district_eligibility/individual/07-hazaribagh.png) | [Map](images/clear_sky/district_eligibility/individual/07-hazaribagh.png) |
| Jamtara | 305 | 15.8% | 297 | 8 | [Map](images/district_eligibility/individual/01-jamtara.png) | [Map](images/clear_sky/district_eligibility/individual/01-jamtara.png) |
| Khunti | 218 | 8.3% | 183 | 35 | [Map](images/district_eligibility/individual/05-khunti.png) | [Map](images/clear_sky/district_eligibility/individual/05-khunti.png) |
| Kodarma | 165 | 9.3% | 92 | 73 | [Map](images/district_eligibility/individual/10-kodarma.png) | [Map](images/clear_sky/district_eligibility/individual/10-kodarma.png) |
| Latehar | 203 | 4.9% | 153 | 50 | [Map](images/district_eligibility/individual/04-latehar.png) | [Map](images/clear_sky/district_eligibility/individual/04-latehar.png) |
| Lohardaga | 109 | 5.9% | 103 | 6 | [Map](images/district_eligibility/individual/12-lohardaga.png) | [Map](images/clear_sky/district_eligibility/individual/12-lohardaga.png) |
| Pakur | 103 | 5.8% | 103 | 0 | [Map](images/district_eligibility/individual/24-pakur.png) | [Map](images/clear_sky/district_eligibility/individual/24-pakur.png) |
| Palamu | 330 | 7.5% | 266 | 64 | [Map](images/district_eligibility/individual/15-palamu.png) | [Map](images/clear_sky/district_eligibility/individual/15-palamu.png) |
| Pashchimi Singhbhum | 153 | 2.1% | 153 | 0 | [Map](images/district_eligibility/individual/06-pashchimi-singhbhum.png) | [Map](images/clear_sky/district_eligibility/individual/06-pashchimi-singhbhum.png) |
| Purbi Singhbhum | 131 | 3.8% | 131 | 0 | [Map](images/district_eligibility/individual/09-purbi-singhbhum.png) | [Map](images/clear_sky/district_eligibility/individual/09-purbi-singhbhum.png) |
| Ramgarh | 91 | 7.1% | 82 | 9 | [Map](images/district_eligibility/individual/21-ramgarh.png) | [Map](images/clear_sky/district_eligibility/individual/21-ramgarh.png) |
| Ranchi | 447 | 8.8% | 320 | 127 | [Map](images/district_eligibility/individual/23-ranchi.png) | [Map](images/clear_sky/district_eligibility/individual/23-ranchi.png) |
| Sahibganj | 31 | 1.5% | 31 | 0 | [Map](images/district_eligibility/individual/13-sahibganj.png) | [Map](images/clear_sky/district_eligibility/individual/13-sahibganj.png) |
| Saraikela-Kharsawan | 173 | 6.6% | 165 | 8 | [Map](images/district_eligibility/individual/02-saraikela-kharsawan.png) | [Map](images/clear_sky/district_eligibility/individual/02-saraikela-kharsawan.png) |
| Simdega | 194 | 5.2% | 194 | 0 | [Map](images/district_eligibility/individual/03-simdega.png) | [Map](images/clear_sky/district_eligibility/individual/03-simdega.png) |

## Dataset and interpretation

- District maps follow the existing map-label convention: a rasterized district polygon is represented if at least half of its cells in the analysis grid overlap the study mask. That yields the 24 Jharkhand district footprints in the bundled overlay. Districts are shown alphabetically; no new rank is created.
- Because the study mask and all-India district geometry come from different supplied boundaries, 654 mapped study cells fall outside those 24 district footprints. The new inventory includes them as a separate boundary-overlay remainder instead of assigning them to the nearest district or presenting surrounding districts as part of Jharkhand. In the supplied run, 39 of these cells pass Stage 2. Original polygon names appear in the cell inventory for audit; the overlay is not a cadastral boundary.
- Candidate footprints are intersected with district cell membership, not assigned in full to a primary district. The existing district-best shortlist and statewide rankings remain unchanged.
- **No retained candidate footprint does not imply zero solar potential.** For example, Dumka contains 497 km² of eligible land; the current statewide seed, growth and minimum-capacity scenario retains none there. Smaller or differently configured projects would need separate screening and validation.
- Eligible energy is theoretical full-build-out on retained input cells under the same assumptions as Stage 1, not measured generation or a permitted development plan.

## Reproduce the additional outputs

```bash
python run_pipeline.py --tables
python run_pipeline.py --tables --radiation-mode clear_sky
```

With `real_data/districts.geojson` present, the pipeline always saves the atlas and district maps in `outputs/maps/district_eligibility/`. The `--tables` flag also saves:

- `outputs/tables/district_eligibility_summary.csv` — district area, Stage 2 eligibility, retained and non-retained area, theoretical eligible and candidate energy; boundary remainder included. Additional road metrics count eligible cells with finite nonnegative road distance, mean/median distance (km), and count and percentage within 5 km (denominator: eligible cells with valid road distance).
- `outputs/tables/district_eligible_cells.csv` — one row for every eligible cell, including cell-centre coordinates, raster indices, area, final suitability score, theoretical annual energy, original district polygon name, and retained candidate ID (0 means not retained). Additional columns report the main-road grid distance, nearest mapped place name and GeoNames ID (if available), and its projected straight-line distance in kilometres. Cell coordinates are screening locations, not confirmed plant sites.

Explicit mode writes equivalent files under `outputs/maps/clear_sky/` and `outputs/tables/clear_sky/`. The generated maps and both CSVs are optional reporting outputs; `outputs/` and `real_data/` remain Git-ignored.


### Optional geographic context inputs

- `real_data/places_context.geojson`: recreated with `pip install geonamescache==3.0.2` and `python data_prep/geonames/make_place_layer.py` from the project root. The project ZIP already includes this layer; it is not required to run Stage 1–3. If absent, populated-place labels and nearest-place values are omitted.
- `real_data/roads_context.geojson`: to display actual road geometry, distinct motorway/trunk, primary and secondary road categories, and selected mapped road names or route references, optionally run `python data_prep/osm/export_road_context.py`. The script uses the same OSM road tags and tiled Overpass download helper as the existing infrastructure-preparation script; the request can be slow and requires Internet access. The vector layer is not bundled. In its absence the maps display the original road raster instead. Do not infer road names from road pixels. The supplied original road-distance raster's exact extraction date and road-tag provenance remain unverified.
- Both files live in the existing Git-ignored `real_data/` directory. Geographic context is generated after all three stages and **never** modifies cutoffs, weights, energy values, candidate grouping or statewide rankings.
