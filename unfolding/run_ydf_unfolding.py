import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import json

from Omnifold.omnifold_ydf import omnifold_ydf
from Omnifold.features import make_features, make_cfg, make_theta_and_scale
from helpers.read_data import save_events
from helpers.data_loading import get_all_data_omnifold

DATA_DIR = Path(os.environ.get("HWW_DATA_DIR", REPO_ROOT / "data"))

gen_DIR_hww    = str(DATA_DIR / "hww_METisNeutrino/full_selection/gen")
reco_DIR_hww   = str(DATA_DIR / "hww_METisNeutrino/full_selection/reco")
gen_DIR_ttbar  = str(DATA_DIR / "ttbar_METisNeutrino/full_selection/gen")
reco_DIR_ttbar = str(DATA_DIR / "ttbar_METisNeutrino/full_selection/reco")
gen_DIR_wwjj   = str(DATA_DIR / "wwjj_METisNeutrino/full_selection/gen")
reco_DIR_wwjj  = str(DATA_DIR / "wwjj_METisNeutrino/full_selection/reco")


OUTDIR = str(REPO_ROOT / "unfolding" / "runs" / "ydf_datahww_priorwwjjttbar")
os.makedirs(OUTDIR, exist_ok=True)


prior_gen_events, prior_reco_events, data_gen_events, data_reco_events = get_all_data_omnifold(
    prior_gen_events_path=[gen_DIR_ttbar, gen_DIR_wwjj],
    prior_reco_events_path=[reco_DIR_ttbar, reco_DIR_wwjj],
    data_gen_events_path=gen_DIR_hww,
    data_reco_events_path=reco_DIR_hww,
    # closure_test=True,
    verbose=True,
)

assert data_gen_events is not None

features = [
    # Individual kinematics
    "j1_pt", "j1_eta",
    "j2_pt", "j2_eta",
    "electron_pt", "muon_pt",
    "met_pt",

    # Dijet system
    "m_jj", "jj_delta_eta", "jj_delta_phi", 

    # Dilepton system
    "ll_mass", "ll_pt", "ll_delta_R",

    # Jet-lepton system
    "j1_lep_delta_eta", "j2_lep_delta_eta",
    "j1_lep_delta_R", "j2_lep_delta_R",
]

feature_cfg = make_cfg(features)

# # Augment the prior events by rotating and inverting them
# print("Augmenting prior events by rotating and inverting...")
# prior_reco_events = prior_reco_events.rotate_to_j1()
# prior_gen_events = prior_gen_events.rotate_to_j1()
# data_reco_events = data_reco_events.rotate_to_j1()
# data_gen_events = data_gen_events.rotate_to_j1()
# print(f"Augmented prior reco events: {len(prior_reco_events)}")
# print(f"Augmented prior gen events: {len(prior_gen_events)}")

# rng = np.random.default_rng(42)
# idx = rng.choice(len(prior_reco_events), size=len(data_reco_events), replace=False)
# prior_reco_events = prior_reco_events[idx]
# prior_gen_events  = prior_gen_events[idx]

prior_reco_features = make_features(prior_reco_events, feature_cfg)
prior_gen_features  = make_features(prior_gen_events, feature_cfg)
data_reco_features = make_features(data_reco_events, feature_cfg)
data_gen_features = make_features(data_gen_events, feature_cfg)


theta0, theta_unknown_S, _ = make_theta_and_scale(prior_gen_features, prior_reco_features, data_reco_features)

ITERATIONS = 2


# Run Omnifold with YDF
weights = omnifold_ydf(
    theta0=theta0,
    theta_unknown_S=theta_unknown_S,
    iterations=ITERATIONS,
    feature_names=features,
    verbose=True,
    save_report_path=OUTDIR,
    num_trees=400,
    max_depth=4,
)


np.save(os.path.join(OUTDIR, "weights.npy"), weights)
save_events(prior_gen_events,       os.path.join(OUTDIR, "prior_gen_matched.parquet"))
save_events(prior_reco_events,      os.path.join(OUTDIR, "prior_reco_matched.parquet"))
save_events(data_gen_events,  os.path.join(OUTDIR, "data_gen_matched.parquet"))
save_events(data_reco_events, os.path.join(OUTDIR, "data_reco_matched.parquet"))

with open(os.path.join(OUTDIR, "features.json"), "w") as f:
    json.dump(features, f, indent=2)

final_reco_weights  = np.asarray(weights[-1, 0, :])
final_truth_weights = np.asarray(weights[-1, 1, :])

assert np.isfinite(final_reco_weights).all()
assert np.isfinite(final_truth_weights).all()

print(
    "Final reco weights:  "
    f"mean={final_reco_weights.mean():.3f}, "
    f"std={final_reco_weights.std():.3f}, "
    f"min={final_reco_weights.min():.3f}, "
    f"max={final_reco_weights.max():.3f}"
)
print(
    "Final truth weights: "
    f"mean={final_truth_weights.mean():.3f}, "
    f"std={final_truth_weights.std():.3f}, "
    f"min={final_truth_weights.min():.3f}, "
    f"max={final_truth_weights.max():.3f}"
)
