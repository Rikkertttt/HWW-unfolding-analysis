# This code is used to convert ROOT files to Parquet files, while applying event selection filters.
# This code is meant to be used in parallel, if access to HTCondor is not available,
# it is recommended to use the sequential version of this code: root_to_parquet_seq.py

import argparse
from collections import defaultdict
import os
import re
import sys
from typing import Literal

ROOT_DIR = "/user/rvanrhee/projects_rik/HWW-unfolding-analysis"
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if f"{ROOT_DIR}/data_prep" not in sys.path:
    sys.path.insert(0, f"{ROOT_DIR}/data_prep")

import event_selection_filters as filter  # type: ignore[import-not-found]
import helpers.read_data as rd  # type: ignore[import-not-found]
import helpers.read_data_DAOD as rdDAOD  # type: ignore[import-not-found]

FileFormat = Literal["delphes", "physlite"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, help="Full path to ROOT file")
    parser.add_argument("--savedir", required=True, help="Base save directory for parquet output")
    parser.add_argument(
        "--format",
        choices=["auto", "delphes", "physlite"],
        default="auto",
        help="Input ROOT schema (default: auto-detect Delphes vs DAOD_PHYSLITE)",
    )
    parser.add_argument(
        "--met-is-neutrino",
        action="store_true",
        default=False,
        help="Use neutrino sum as gen MET instead of GenMissingET / MET_Truth branch",
    )
    parser.add_argument(
        "--no-recompute-met",
        action="store_true",
        default=False,
        help="(PHYSLITE only) Leave reco MET at zero instead of recomputing from selected objects + soft term",
    )
    parser.add_argument(
        "--no-truth-iso",
        action="store_true",
        default=False,
        help="(PHYSLITE only) Disable truth lepton relative isolation cuts",
    )
    return parser.parse_args()


def get_clean_stem(filepath: str) -> str:
    """Strip .root, .pool.root, or .pool.root.<N> suffixes cleanly."""
    name = os.path.basename(filepath)
    name = re.sub(r"\.pool\.root(\.\d+)?$", "", name)
    name = re.sub(r"\.root(\.\d+)?$", "", name)
    return name


def detect_format(requested: str, keys: list[str]) -> FileFormat:
    if requested == "delphes":
        return "delphes"
    if requested == "physlite":
        return "physlite"
    if any("CollectionTree" in k for k in keys):
        return "physlite"
    if any("Delphes" in k for k in keys):
        return "delphes"
    raise ValueError(f"Could not auto-detect ROOT format from keys: {keys}")


def write_counts(counts: dict[str, int], path: str) -> None:
    with open(path, "w") as f:
        for label, n in counts.items():
            f.write(f"{label}:\t{n}\n")


def main() -> None:
    args = parse_args()

    total_reco_counts: dict[str, int] = defaultdict(int)
    total_gen_counts: dict[str, int] = defaultdict(int)

    base_dir = args.savedir.rstrip("/") + "/"
    save_dir_raw = base_dir + "raw/"
    save_dir_pre = base_dir + "preselection/"
    save_dir_full = base_dir + "full_selection/"

    for sub in ("reco/counts", "gen/counts"):
        os.makedirs(save_dir_raw + sub, exist_ok=True)
        os.makedirs(save_dir_pre + sub, exist_ok=True)
        os.makedirs(save_dir_full + sub, exist_ok=True)

    stem = get_clean_stem(args.file)
    root_file = rd.open_root_file(args.file, show_keys=False, verbose=False)
    file_format = detect_format(args.format, list(root_file.keys()))

    print(f"Detected format: {file_format} | Output stem: {stem}")

    if file_format == "delphes":
        tree = root_file["Delphes"]
        reco_event = rd.load_reco_objects(tree, verbose=False)
        gen_event = rd.load_gen_objects(tree, verbose=False, MET_is_neutrino=args.met_is_neutrino)
    elif file_format == "physlite":
        tree = root_file["CollectionTree"]
        reco_event = rdDAOD.load_physlite_reco(
            tree,
            recompute_met=not args.no_recompute_met,
            verbose=False,
        )
        gen_event = rdDAOD.load_physlite_gen(
            tree,
            use_dressed_leptons=True,
            apply_truth_iso=not args.no_truth_iso,
            MET_is_neutrino=args.met_is_neutrino,
            verbose=False,
        )
    else:
        raise ValueError(f"Unsupported format: {file_format}")

    # Save raw data
    rd.save_events(reco_event, f"{save_dir_raw}reco/reco_{stem}_raw.parquet")
    rd.save_events(gen_event, f"{save_dir_raw}gen/gen_{stem}_raw.parquet")

    # Preselection + full selection (reco)
    reco_event, counts = filter.full_preselection(reco_event)
    rd.save_events(reco_event, f"{save_dir_pre}reco/reco_{stem}_pre.parquet")
    reco_event, counts = filter.full_selection(reco_event, counts=counts)
    rd.save_events(reco_event, f"{save_dir_full}reco/reco_{stem}_full.parquet")

    for label, n in counts.items():
        total_reco_counts[label] += n

    # Filter only high-pT generator leptons
    gen_event = rd.EventObjects(
        event_id=gen_event.event_id,
        jets=gen_event.jets,
        electrons=gen_event.electrons[gen_event.electrons.pt > 15],
        muons=gen_event.muons[gen_event.muons.pt > 15],
        met=gen_event.met,
        event_info=gen_event.event_info
    )

    # Preselection + full selection (gen)
    gen_event, counts = filter.full_preselection(gen_event)
    rd.save_events(gen_event, f"{save_dir_pre}gen/gen_{stem}_pre.parquet")
    gen_event, counts = filter.full_selection(gen_event, counts=counts)
    rd.save_events(gen_event, f"{save_dir_full}gen/gen_{stem}_full.parquet")

    for label, n in counts.items():
        total_gen_counts[label] += n

    write_counts(total_reco_counts, f"{save_dir_full}reco/counts/counts_{stem}.txt")
    write_counts(total_gen_counts, f"{save_dir_full}gen/counts/counts_{stem}.txt")

    print("\nReco -----------------------")
    for label, n in total_reco_counts.items():
        print(f"N after {label}:\t\t{n}")

    print("\nGen -----------------------")
    for label, n in total_gen_counts.items():
        print(f"N after {label}:\t\t{n}")


if __name__ == "__main__":
    main()