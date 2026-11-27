# Plotting and analysis scripts

The directory is organized by analysis task. Figure numbers follow the manuscript's Results captions. Some scripts generate individual panels, supplementary figures, or earlier layouts. Use the final figure source files to confirm panel assignments.

## Main figures

| Manuscript figure | Scripts | Coverage |
| --- | --- | --- |
| Fig. 1 — Benchmark overview | — | The source for the framework diagram has not been identified. |
| Fig. 2a — Method performance across metrics | `figures/performance/bubble_image.py`, `figures/performance/bullet_all.py` | Weighted-rank bubble plots with different metric selections and layouts. |
| Fig. 2b,c — Agreement between metrics | `figures/performance/spearman_metrix.py` | Pairwise Spearman rank correlations between metrics. |
| Fig. 2d — Shared detection metrics | `figures/robustness_resources/robustness_bars.py` | Compares 16 methods on metrics shared by the two benchmark workbooks. Supplementary figures also import its data loader. |
| Fig. 3 — Xenium breast cancer case and cross-dataset performance | `figures/performance/xenium2_16methods_bar.py`, `figures/performance/xenium_boxplots.py` | The bar chart uses `metrics_transcript_xenium_2.csv` and is labeled Fig. 3b in its source. The boxplots correspond to Fig. 3c,d and cover ten Xenium datasets. |
| Fig. 4 — Downstream contamination in Xenium 8 renal cancer | `analysis/xenium8_contamination/` | `xenium8_contamination.py` generates an overview. `xenium8_mask.py`, `xenium8_joint.py`, `xenium8_cumulative_profile.py`, and `xenium8_bullet.py` plot mask and transcript details, local density, cumulative distance profiles, and foreign transcript composition, respectively. |
| Fig. 5 — Robustness and challenging scenarios | `figures/robustness_resources/main_fig_robustness.py`, `main_fig_memory_box.py`, `supplement_8.py`, `supplement_7.py` | Covers platform and tissue effects, cell density, peak memory, and scaling with dataset size. Check the final figure for the panel order. |
| Fig. 6a — Runtime and memory matrix | `figures/robustness_resources/resource_matrix.py` | Runtime and peak CPU and GPU memory by method and dataset. |
| Fig. 6b — Method selection workflow | — | The source for the workflow diagram has not been identified. |

## Supplementary figures and utilities

| Directory | Contents |
| --- | --- |
| `figures/performance/` | `method_metric_heatmap.py` plots ranks by method and metric. `method_dataset_heatmap.py` plots composite ranks by method and dataset. `heatmap_image_1.py` plots normalized image segmentation metrics. `line_image.py` generates quadrant plots. Their legacy output prefixes `fig1` and `fig2` refer to earlier layouts. |
| `figures/robustness_resources/` | `supplement_1.py` plots robustness. `supp_figB_rank_consistency.py` compares rankings across datasets. `supplement_5.py` plots run status, `supplement_7.py` plots resource scaling, `supplement_8.py` relates accuracy to dataset features, `supplement_9.py` stratifies performance, and `supplement_10.py` combines supplementary heatmaps. `resource_scalability.py` fits an alternate scaling analysis. `supp_common.py` is the shared data loader. |
| `figures/downstream_contamination/` | `supplement_3.py` plots cell recovery, contamination, and the composition of foreign transcripts. |
| `analysis/xenium8_contamination/` | `panel.py` defines configuration and marker panels. `common.py` loads masks, protein images, and transcripts and checks registration. |

## Running the scripts

Run a script from its own directory or pass its absolute path to Python. Set any `yourpath` placeholders and check the input and output settings before running. Some scripts default to the current user's Desktop, while the Xenium 8 analysis uses external Linux paths. Figure generation requires the corresponding benchmark data and Python packages.

The scripts that import `workbook_schema.py` use English worksheet and column names in their defaults and recognize known aliases from earlier workbooks.

## File history

- The resource matrix script was formerly `efficiency.py`. The retained English script lives at `figures/robustness_resources/resource_matrix.py`.
- The original `supplement_2.py`, `supplement_6.py`, and `supplement_11.py` are now `supp_figB_rank_consistency.py`, `supp_common.py`, and `main_fig_robustness.py`. `bar_chart.py` and `supplement_4.py` were consolidated into `robustness_bars.py`, which includes the CosMx dataset alias.
- The earlier `lifang.py` generated figures for 13 methods and 17 datasets and was removed. The Xenium 8 scripts formerly named `xenium8_comination.py`, `temp.py`, `tempp.py`, and `temppp.py` were given descriptive filenames.
- `LevelSetSegmentationModel.vtk`, a 3D Slicer data file, was previously moved to the Desktop.
