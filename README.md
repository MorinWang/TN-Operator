# Code and data for "A displacement rule bounds how coarse the flow of a transport simulation may be"

## Download

- Repository: [github.com/MorinWang/TN-Operator](https://github.com/MorinWang/TN-Operator)
- Everything as one zip file: [TN-Operator-main.zip](https://github.com/MorinWang/TN-Operator/archive/refs/heads/main.zip)
- With git: `git clone https://github.com/MorinWang/TN-Operator.git`

Built on 28 December 2026 by `code/make_nature_package.py` from the project folder. Every file here is a copy or a format
conversion; no number is computed in this folder.

| folder or file | content |
|---|---|
| `source_data/` | Source data of main Figs 1–5 and Extended Data Figs 1–10: one CSV per panel, one workbook per figure (127 panel tables, 87 images) |
| `FIGURE_MAP.csv` | for each panel: its source data file, the script that draws it and the script that assembles the figure |
| `text_values.csv` | every number that the text quotes (1,157 keys), as printed, with the part of the paper that quotes it |
| `results_csv/` | every result file of the runs as CSV (1,305 JSON files in 6,658 tables, 5,227,208 values) and 1,321 small arrays |
| `arrays_index.csv` | every binary array and checkpoint in `results/` (3,682 entries) with shape and type |
| `code/` | solvers, data generation, training, evaluation and analysis; `code/servers/` holds the queue scripts as they ran on each server |
| `figs/` | plotting code, one script per figure |
| `data_gen/`, `checks/` | data generators and the first representation checks |
| `CODE_INDEX.csv` | every code file with the description from its header |
| `requirements.txt` | Python packages of the last server on which the runs were made |
| `MANIFEST.csv` | every file of this folder with size and SHA-256 |

## Source data of the figures

`source_data/Fig1/Fig1_a.csv` is panel a of Fig. 1, and so on; `Source_Data_Fig1.xlsx` holds the same tables, one sheet
per panel. The plotting code writes these tables from the drawn panel itself (`figs/style.py`, `dump_source`), one row
per plotted point, so that a table cannot differ from its panel.

| column | meaning |
|---|---|
| `axes`, `axes_title` | index and title of the axes inside the panel |
| `kind` | `line` (lines and markers), `point` (scatter), `bar` (x, y of the origin, width, height), `segment` (error bars: x, y to `width_or_x1`, `height_or_y1`), `band_outline` (vertices of a shaded band), `image`, `xtick`/`ytick` (category labels and positions) |
| `series` | legend label of the series; for an image, the name of the CSV file that holds it |
| `x_label`, `y_label` | axis labels with units |
| `x`, `y`, `width_or_x1`, `height_or_y1` | the values; for an image, the corner and the size of its extent |

An image file (`Fig1_a_image1.csv`) is the array shown, as a matrix without header, in the row order of the stored array.

## Numbers in the text

`text_values.csv` lists the keys of `results/paper_values_1227b.json`, which `code/paper_values2.py` computes from the
result files. The text of the paper is filled from these keys. The column `quoted in` says where a key is used
(main text and legends, Methods, Supplementary Information); a key without an entry belongs to an earlier version.

## Result files as CSV

`results_csv/` mirrors `results/`. A JSON file `x.json` becomes `x.<table>.csv`:

| table | content |
|---|---|
| `scalars` | single values, one per row, with their place in the file as `key` (levels joined by dots) |
| `root`, or the name of a level | records: entries of the same kind as rows. The columns `key`, `key2`, … hold the names of the entries (or their position in a list), from the outer level inwards |
| `….series`, `….series2` | lists of equal length as columns, `i` counts along the list; the key columns say which entry a row belongs to |
| `….matrix` | a list of lists, one inner list per row (`c0`, `c1`, …) |
| `….long` | anything else: `index` and `value` |

Lists of at most four values are written as `name[0]`, `name[1]`, … next to the scalars. An empty cell is a value that
the entry does not have. Every value of every JSON file is in exactly one cell; the build checks the count, and
`code/check_nature_package.py` compares the values, the panel tables, the images and the arrays with their sources.

Arrays of at most 10,000 values (curves, spectra, small slices) are written as `x.array.csv`, a matrix without header;
complex arrays as `x.array_re.csv` and `x.array_im.csv`. Larger arrays (fields, phase-space planes, field histories,
about 3 GB) and model checkpoints are not in this repository; `arrays_index.csv` lists each of them with shape and type.

## Code

The folders keep the layout of the project: the scripts read and write `results/` next to `code/` and read the data
sets from the directories given on their command lines. The code is the working copy of the project; for this release
only header comments were shortened and machine paths replaced (`PROJECT_DIR`, `SERVER`, `PORT`). `code/servers/` holds, for each of the four servers, the queue
scripts in the form in which they ran; `code/servers/tnopgpu4/snapshot_1228/` is the complete code folder of the last
server on 28 December 2026. Scripts that changed between runs are kept under the names the queue scripts call:
`knd_replay_v1.py` (the first `knd_replay.py`), `knd_replay2.py`, `knd_replay3.py`, `knd_replay4.py` (the same file as
the current `knd_replay.py`) and `b2d_rule2.py` (before the options `--extrap` and `--no_operator` of `b2d_rule.py`).

Full simulation snapshots and training data are not part of this folder. `results_csv/datasets_meta/` lists the
parameters of the nine data sets of the last server, and `requirements.txt` its Python packages (Python 3.13,
PyTorch 2.8, NumPy 2.1, one NVIDIA A100 40 GB; the figures need matplotlib, pandas, openpyxl and PyMuPDF in addition); the generators (`code/gen_decay.py`,
`data_gen/`, `code/knd_*.py`) and the queue scripts in `code/servers/` reproduce the data.
