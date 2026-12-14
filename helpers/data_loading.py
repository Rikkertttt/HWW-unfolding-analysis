import os
from pathlib import Path
from typing import List, NamedTuple, Optional, Union
from helpers.read_data import EventObjects, load_multiple_events, match_events


class OmniFoldDataset(NamedTuple):
    """Matched prior and data event sets for OmniFold."""
    prior_gen: EventObjects
    prior_reco: EventObjects
    data_gen: Optional[EventObjects]
    data_reco: EventObjects


def resolve_data_dir(repo_root: Path) -> Path:
    """Resolve the base data directory from HWW_DATA_DIR or <repo_root>/data."""
    data_dir = Path(os.environ.get("HWW_DATA_DIR", repo_root / "data"))
    print(f"Using data directory: {data_dir}")
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}. "
            "Place your data there or set the HWW_DATA_DIR environment variable "
            "(e.g. `export HWW_DATA_DIR=/path/to/data`)."
        )
    return data_dir


def _to_paths(paths: Union[str, List[str]]) -> List[str]:
    """Normalise a single directory path or list of paths to a list."""
    return [paths] if isinstance(paths, str) else paths


def _load_process_events(
    reco_path: str,
    gen_path: Optional[str] = None,
    max_reco_files: Optional[int] = None,
    max_gen_files: Optional[int] = None,
    verbose: bool = False,
    label: str = "",
) -> tuple[Optional[EventObjects], EventObjects]:
    """Load reco (and optional gen) for a single process directory and match them."""
    if verbose:
        print(f"Loading {label} reco: {reco_path}")
    reco = load_multiple_events(DIR=reco_path, max_files=max_reco_files)

    if gen_path is None:
        return None, reco

    if verbose:
        print(f"Loading {label} gen:  {gen_path}")
    gen = load_multiple_events(DIR=gen_path, max_files=max_gen_files)

    gen_mask, reco_mask = match_events(gen, reco)
    gen = gen[gen_mask]
    reco = reco[reco_mask]
    if verbose:
        print(f"  Matched {label} events: {len(reco)}")

    return gen, reco


def _load_sample(
    reco_paths: Union[str, List[str]],
    gen_paths: Optional[Union[str, List[str]]] = None,
    max_reco_files: Optional[int] = None,
    max_gen_files: Optional[int] = None,
    verbose: bool = False,
    label: str = "Sample",
) -> tuple[Optional[EventObjects], EventObjects]:
    """Load and combine one or more process directories into (gen, reco) EventObjects."""
    reco_list = _to_paths(reco_paths)
    if not reco_list:
        raise ValueError(f"{label} reco_paths must not be empty")

    gen_list: Optional[List[str]] = None
    if gen_paths is not None:
        gen_list = _to_paths(gen_paths)
        if len(reco_list) != len(gen_list):
            raise ValueError(
                f"Number of {label.lower()} reco folders ({len(reco_list)}) "
                f"must match number of gen folders ({len(gen_list)})"
            )

    combined_gen: Optional[EventObjects] = None
    combined_reco: Optional[EventObjects] = None

    for i, r_dir in enumerate(reco_list):
        g_dir = gen_list[i] if gen_list is not None else None
        proc_label = f"{label} [{i + 1}/{len(reco_list)}]"
        gen, reco = _load_process_events(
            reco_path=r_dir,
            gen_path=g_dir,
            max_reco_files=max_reco_files,
            max_gen_files=max_gen_files,
            verbose=verbose,
            label=proc_label,
        )
        combined_reco = reco if combined_reco is None else (combined_reco + reco)
        if gen is not None:
            combined_gen = gen if combined_gen is None else (combined_gen + gen)

    assert combined_reco is not None
    if verbose and len(reco_list) > 1:
        print(f"\nTotal combined {label.lower()} events: {len(combined_reco)}")

    return combined_gen, combined_reco


def _split_for_closure_test(
    gen_events: EventObjects,
    reco_events: EventObjects,
) -> OmniFoldDataset:
    """Split matched prior events in half into prior and pseudo-data."""
    half = len(reco_events) // 2
    return OmniFoldDataset(
        prior_gen=gen_events[:half],
        prior_reco=reco_events[:half],
        data_gen=gen_events[half:],
        data_reco=reco_events[half:],
    )


def get_all_data_omnifold(
    prior_reco_events_path: Union[str, List[str]],
    prior_gen_events_path: Union[str, List[str]],
    data_reco_events_path: Optional[Union[str, List[str]]] = None,
    data_gen_events_path: Optional[Union[str, List[str]]] = None,
    max_prior_reco_files: Optional[int] = None,
    max_prior_gen_files: Optional[int] = None,
    max_data_reco_files: Optional[int] = None,
    max_data_gen_files: Optional[int] = None,
    closure_test: bool = False,
    verbose: bool = False,
) -> OmniFoldDataset:
    """Load and match prior (simulation) and data events for OmniFold.

    Prior events are matched gen<->reco by ``(file_id, event_id)``.
    Supports either a single directory path (``str``) or a list of paths
    (``List[str]``) for combining multiple processes (e.g. HWW + ttbar).

    If ``closure_test=True``, the matched prior events are split in half:
    one half is used as the prior, the other as pseudo-data, and external
    data paths are not needed.

    Otherwise, ``data_reco_events_path`` must be provided. ``data_gen_events_path``
    is optional and only used for stress tests where truth-level data is available.
    """
    prior_gen, prior_reco = _load_sample(
        reco_paths=prior_reco_events_path,
        gen_paths=prior_gen_events_path,
        max_reco_files=max_prior_reco_files,
        max_gen_files=max_prior_gen_files,
        verbose=verbose,
        label="Prior",
    )
    if prior_gen is None:
        raise ValueError("Failed to load prior gen events.")

    if closure_test:
        if verbose:
            print("\nClosure test mode: splitting prior into prior / pseudo-data")
        return _split_for_closure_test(prior_gen, prior_reco)

    if data_reco_events_path is None:
        raise ValueError("data_reco_events_path must be provided when closure_test=False")

    data_gen, data_reco = _load_sample(
        reco_paths=data_reco_events_path,
        gen_paths=data_gen_events_path,
        max_reco_files=max_data_reco_files,
        max_gen_files=max_data_gen_files,
        verbose=verbose,
        label="Data",
    )

    return OmniFoldDataset(
        prior_gen=prior_gen,
        prior_reco=prior_reco,
        data_gen=data_gen,
        data_reco=data_reco,
    )
