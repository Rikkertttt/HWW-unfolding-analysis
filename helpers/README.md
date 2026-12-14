# helpers/

Utilities for reading Delphes ROOT trees and Parquet files, manipulating per-event physics objects, and loading/matching prior and data samples for OmniFold.

---

## `read_data.py`

Defines the `EventObjects` container and functions for loading, saving, and matching events from ROOT and Parquet files.

Constants:
- `MUON_MASS_GEV = 0.105658`
- `ELECTRON_MASS_GEV = 0.000511`

### `EventObjects`

Container for index-aligned per-event physics objects (`event_id`, `jets`, `muons`, `electrons`, `met`, and optional `file_id`). Physics object collections are `Momentum4D` Awkward Arrays.

- **`__init__(event_id, jets, muons, electrons, met, file_id=None)`** — Stores the event-level arrays; `file_id` remains `None` until events from multiple files are combined.
- **`__add__(other)`** — Concatenates two `EventObjects` instances. Assigns/offsets `file_id` so each source file keeps a unique integer ID (starting at `0` for `self` if `None`, and offsetting `other` to `max(self.file_id) + 1`), and re-zips any `UnionArray`s to `Momentum4D`.
- **`__getitem__(index)`** — Indexes or slices all underlying arrays (and `file_id` if present) and returns a new `EventObjects`.
- **`__len__()`** — Returns the number of events (`len(self.event_id)`).
- **`rotate(angle)`** — Rotates all objects (`jets`, `muons`, `electrons`, `met`) in `phi` by `angle` radians, wrapping the result to $[-\pi, \pi]$.
- **`rotate_to_j1()`** — Rotates each event in `phi` so that the leading jet (`self.jets[:, 0]`) sits at $\phi = 0$, wrapping to $[-\pi, \pi]$.
- **`invert()`** — Inverts all objects in $\eta$ (`-arr.eta`).

### Functions

- **`open_root_file(path, show_keys=False, verbose=False)`** — Opens a ROOT file using `uproot.open`, optionally printing its top-level keys and verbose status output.
- **`make_four_momentum(pt, eta, phi, mass)`** — Zips `pt`, `eta`, `phi`, and `mass` Awkward Arrays into a `Momentum4D` record array.
- **`load_reco_objects(tree, verbose=False)`** — Loads reconstructed `Jet` (with `btag`), `Muon` (with `charge` and `MUON_MASS_GEV`), `Electron` (with `charge` and `ELECTRON_MASS_GEV`), and `MissingET` (`eta=0`, `mass=0`) branches from a Delphes `TTree`, returning an `EventObjects` with `event_id = np.arange(tree.num_entries)`.
- **`load_gen_objects(tree, verbose=False, MET_is_neutrino=False)`** — Loads generator-level `GenJet` (with `btag`), status-1 muons and electrons from `Particle` (selected by `|PID| == 13` and `|PID| == 11`, with `charge`), and generator-level MET. When `MET_is_neutrino=False`, MET is taken from `GenMissingET`; when `MET_is_neutrino=True`, it is computed by summing status-1 neutrinos (`|PID| == 12` or `14`) from `Particle`.
- **`save_events(events, path)`** — Writes an `EventObjects` instance to a Parquet file via `ak.to_parquet`, including `file_id` if set.
- **`load_events(path)`** — Reads an `EventObjects` instance from a Parquet file saved by `save_events`, restoring the `Momentum4D` record parameter on `jets`, `muons`, `electrons`, and `met` (and loading `file_id` if present).
- **`load_multiple_events(DIR, max_files=None)`** — Loads sorted `.parquet` files from `DIR` (optionally capped at `max_files`) via `load_events` and combines them with `+` (`EventObjects.__add__`). Raises `ValueError` if no Parquet files are found.
- **`match_events(event_1, event_2)`** — Matches two `EventObjects` instances on `(file_id, event_id)` pairs using `np.intersect1d` and returns boolean masks `(mask_1, mask_2)` selecting the common events. Both inputs must have `file_id` set.

---

## `data_loading.py`

High-level data resolution, process-level loading, and OmniFold dataset preparation built on `read_data.py`.

### `OmniFoldDataset`

`NamedTuple` holding `(prior_gen, prior_reco, data_gen, data_reco)` `EventObjects` (supports both tuple unpacking and named attribute access).

### Functions

- **`resolve_data_dir(repo_root)`** — Resolves the base data directory from the `HWW_DATA_DIR` environment variable, falling back to `<repo_root>/data`. Raises `FileNotFoundError` if the directory does not exist.
- **`_to_paths(paths)`** — Normalises a single directory path (`str`) or `List[str]` into a `List[str]`.
- **`_load_process_events(reco_path, gen_path=None, max_reco_files=None, max_gen_files=None, verbose=False, label="")`** — Internal helper that loads reconstructed events from `reco_path` (and optionally generator-level events from `gen_path`) via `load_multiple_events`. When `gen_path` is provided, matches gen and reco events with `match_events` and returns `(gen, reco)` filtered to matched events; otherwise returns `(None, reco)`.
- **`_load_sample(reco_paths, gen_paths=None, max_reco_files=None, max_gen_files=None, verbose=False, label="Sample")`** — Normalises `str | List[str]` paths, validates that reco and gen path lists match in length, loads each process via `_load_process_events`, and combines them with `+` into `(gen, reco)`.
- **`_split_for_closure_test(gen_events, reco_events)`** — Splits matched prior events in half (`[:half]` as prior, `[half:]` as pseudo-data) and returns an `OmniFoldDataset`.
- **`get_all_data_omnifold(prior_reco_events_path, prior_gen_events_path, data_reco_events_path=None, data_gen_events_path=None, max_prior_reco_files=None, max_prior_gen_files=None, max_data_reco_files=None, max_data_gen_files=None, closure_test=False, verbose=False)`** — Loads and matches prior (simulation) and data events for OmniFold, returning an `OmniFoldDataset`:
  - Accepts either a single directory path (`str`) or a list of directory paths (`List[str]`) to combine multiple processes (e.g., `ttbar` + `wwjj`).
  - Uses explicit per-sample file limits (`max_prior_reco_files`, `max_prior_gen_files`, `max_data_reco_files`, `max_data_gen_files`).
  - When `closure_test=True`, splits the matched prior events in half via `_split_for_closure_test` without requiring external data paths.
  - When `closure_test=False`, requires `data_reco_events_path` and optionally loads `data_gen_events_path` (for stress tests where truth-level data is available).

---

## `plotting_features.py`

Histogram plotting utilities for inspecting and comparing Awkward Array observables.

### Functions

- **`plot_hist(data, filename=None, *, show=False, title="", xlabel="", ylabel="Entries", show_mean_std=False, bins=50, density=False)`** — Converts `data` with `ak.to_numpy` and plots a step histogram, returning `(fig, ax)`. Supports normalisation (`density=True`), an optional `Entries` / `Mean` / `Std` annotation box (`show_mean_std=True`), displaying via `plt.show()` (`show=True`), and saving both `<filename>.pdf` and `<filename>.png` when `filename` is given.
- **`plot_comparison_hist(data, datanames=None, filename=None, *, show=False, title="", xlabel="", ylabel="Entries", bins=50, density=False, ratio=False, xlim=None)`** — Flattens each `ak.Array` in `data` (`ak.ravel`) and plots overlaid step histograms using shared bin edges spanning the global min/max across all datasets, returning `(fig, ax_main)`. Supports custom legend labels (`datanames`), normalisation (`density=True`), x-axis bounds (`xlim`), an optional lower ratio panel relative to the first dataset (`ratio=True`, y-limits `(0.5, 1.5)`), displaying (`show=True`), and saving `<filename>.pdf` when `filename` is given.

