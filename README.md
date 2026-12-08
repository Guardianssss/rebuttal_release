# Supporting data for the ICASSP 2027 submission

Run logs behind the numbers quoted in the author response, plus a script that recomputes them.

```
python3 scripts/verify_all.py
```

Each check prints what it computed next to what the response says. All 30 pass here.

## Where each number comes from

| Claim | Value | File |
|---|---|---|
| Reduction against RRT*former, seven wind-estimate perturbations | 35.0 to 39.9% | `data/rebuttal_2027_wind_perturbation/v_*_runs.csv` |
| Success rate, same perturbations | 100% | same |
| Runs solved by all five planners at 300, 600, 1000 iterations | 411 | `data/fixed_budget__b{300,600,1000}_runs.csv` |
| Reduction on that cohort | 29.3 to 52.0% | same |
| Eq. (1) against full induced+profile+parasite power, Energy-Frontier | 60.4% to 65.4% | `data/representative_paths__path_archive_runs.csv`, `data/building_dense_0002__u2.npz` |
| Same, Energy-RRT* | 69.3% to 73.7% | same |
| Same, Wind-Cone | 38.0% to 43.6% | same |
| Climb on the WING-RRT* routes | 0.4 m | same |
| Re-integration at 0.25 m instead of per edge | at most 0.94% per path | `data/collision_checked_spline_paths.csv` |
| Runs above 15 m/s mean airspeed | 8 of 9136, all baselines | `data/stage2_combined_main_runs.csv` |
| Maximum mean airspeed | 13.63 m/s | same |
| Runs left by a 12 m/s cap, and the reductions | 791 runs / 265 scenarios, 36.9% and 34.7% | same |
| Cost of random ranking | 29.9% energy, 95% CI 27.1 to 32.9% | `data/complete_components_first_b600cap_paired.csv` |
| Removing the projection-aware prefilter | 1.7 J, 12.8% search time | `data/supplementary_first_b600cap_paired.csv` |
| Scenarios where the Energy-A* route exceeds the Distance-A* route | 82.6% | `data/fixed_budget__b1000_runs.csv`, `data/stage2_combined_main_runs.csv` |
| Success at 300 / 600 / 1000 iterations | 96.4 / 100 / 100% | `data/fixed_budget__b{300,600,1000}_runs.csv` |

## What is in data/

The two largest files are run tables. `stage2_combined_main_runs.csv` has one row per
first-solution attempt, 9180 of them over 270 test scenarios and twelve planners; the columns
cover energy, length, planning time, expansion counts, airspeed, headwind exposure and a per-run
timing breakdown. `fixed_budget__b300_runs.csv` and its two siblings hold the same scenarios at
three iteration budgets, which is what the convergence cohort and the success-rate table need.

`representative_paths__path_archive_runs.csv` stores the waypoints of 1147 successful paths so
that any path can be rescored without rerunning a planner. It also carries the energy split into
aerodynamic, climb and descent parts. That split is what separates the two terms discussed in the
response.

`building_dense_0002__u2.npz` is the CFD case those paths were flown in: obstacle map, 3-D wind
field, endpoints, teacher paths. With this file the energy of any path can be recomputed from
nothing else.

Under `rebuttal_2027_wind_perturbation/` there are seven reruns of WING-RRT*, RRT*former and
NIRRT* where only the planner's wind input was perturbed. Each condition comes as `_runs.csv`
(one row per run), `_summary.csv`, and `_metadata.json`. The metadata is worth opening: it has
the full command line, the package versions and a sha256 of each source file touched, so a
condition can be reproduced even if the code moves.

Two smaller CSVs support the remaining points. `collision_checked_spline_paths.csv` records the
B-spline fit accepted only where the distance to the nearest obstacle never decreased, and
`energy_decomposition.csv` gives the aerodynamic and climb terms of Eq. (1) separately. The
ablation pairs and their Wilcoxon tests, i.e. the numbers in Table 2 of the paper, are in
`complete_components_first_b600cap_paired.csv` and `supplementary_first_b600cap_{paired,tests}.csv`.

## Regenerating a run

The logs in `data/` are self-contained, so the checks do not need the planning code. To reproduce
a perturbation condition, take the flags from its `_metadata.json` and run the suite:

```
python3 3D/benchmark_planner_suite_3d.py \
  --geometry GEOM_DIR --wind WIND_DIR --map-list MAPS_TXT \
  --planners cnn_rrt_star rrtformer_3d nrrt_star_3d --reference cnn_rrt_star \
  --num-maps 1 --pairs-per-map 4 --runs 4 --sample-steps 600 --stop-policy first \
  --cnn-prefilter-model 3D/models/final_cnn_rrt_star/prefilter_v5a0.pt \
  --rrtformer-model 3D/models/learning_baselines/rrtformer_3d.pt \
  --nrrt-model 3D/models/learning_baselines/nrrt_star_3d.pt \
  --wind-estimate-rotation-deg -30 \
  --workers 1 --torch-threads 1 --no-faiss --seed 42 --output OUT.csv
```

The scene directory is not included; `wind_150.npy` from the Fluent batch corresponds to
`building_dense_0002`. Absolute paths in the metadata were replaced by `<PROJECT_ROOT>` so the
logs are not tied to one machine.

## Requirements

`pandas` and `numpy`, nothing else.

## Licence

Data under CC BY 4.0, code under MIT. Please cite the paper if you use either.
