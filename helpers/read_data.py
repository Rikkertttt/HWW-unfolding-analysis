import os
import awkward as ak
import numpy as np
import uproot
import vector
from typing import Optional

vector.register_awkward()

MUON_MASS_GEV = 0.105658
ELECTRON_MASS_GEV = 0.000511


class EventObjects:
    """Per-event physics objects for a single file or combined sample.

    All arrays are index-aligned. ``file_id`` is ``None`` until events
    from multiple files are combined via ``__add__``.
    """
    def __init__(
        self,
        event_id:  np.ndarray,
        jets:      ak.Array,
        muons:     ak.Array,
        electrons: ak.Array,
        met:       ak.Array,
        file_id:   Optional[np.ndarray] = None,
        event_info: Optional[ak.Array] = None
    ):
        self.event_id  = event_id
        self.jets      = jets
        self.muons     = muons
        self.electrons = electrons
        self.met       = met
        self.file_id   = file_id
        self.event_info = event_info

    def __add__(self, other: "EventObjects") -> "EventObjects":
        """Concatenate two EventObjects with unique file_id values.
        Self keeps its existing file_id (or 0 if single file),
        other is offset so its file_id values start at max(self.file_id) + 1.
        """
        # Determine file_id for self
        if self.file_id is None:
            self_file_id = np.zeros(len(self.event_id), dtype=int)
            next_id = 1 if len(self.event_id) > 0 else 0
        else:
            self_file_id = self.file_id
            next_id = int(self.file_id.max()) + 1 if len(self.file_id) > 0 else 0

        # Determine file_id for other
        if other.file_id is None:
            other_file_id = np.full(len(other.event_id), next_id, dtype=int)
        else:
            min_id = int(other.file_id.min()) if len(other.file_id) > 0 else 0
            other_file_id = other.file_id - min_id + next_id

        def cat(a, b):
            c = ak.concatenate([a, b])
            if c.fields and isinstance(c.layout, ak.contents.UnionArray):
                c = ak.zip({f: c[f] for f in c.fields}, with_name="Momentum4D")
            return c

        if self.event_info is not None and other.event_info is not None:
            combined_info = ak.concatenate([self.event_info, other.event_info])
        else:
            combined_info = None

        return EventObjects(
            event_id  = np.concatenate([self.event_id,  other.event_id]),
            jets      = cat(self.jets,      other.jets),
            muons     = cat(self.muons,     other.muons),
            electrons = cat(self.electrons, other.electrons),
            met       = cat(self.met,       other.met),
            file_id   = np.concatenate([self_file_id, other_file_id]),
            event_info = combined_info
        )

    def __getitem__(self, index):
        return EventObjects(
            event_id    =self.event_id[index],
            jets        =self.jets[index],
            muons       =self.muons[index],
            electrons   =self.electrons[index],
            met         =self.met[index],
            file_id     =self.file_id[index] if self.file_id is not None else None,
            event_info  =self.event_info[index] if self.event_info is not None else None,
        )

    def __len__(self) -> int:
        return len(self.event_id)

    def rotate(self, angle: float):
        """Rotate all events in phi by angle (radians). Result is wrapped to [-π, π]."""

        def shift_phi(arr: ak.Array) -> ak.Array:
            new_phi = arr.phi + angle
            new_phi = (new_phi + np.pi) % (2 * np.pi) - np.pi
            return ak.with_field(arr, new_phi, "phi")

        return EventObjects(
            event_id  = self.event_id,
            jets      = shift_phi(self.jets),
            muons     = shift_phi(self.muons),
            electrons = shift_phi(self.electrons),
            met       = shift_phi(self.met),
            file_id   = self.file_id,
            event_info= self.event_info
        )

    def rotate_to_j1(self):
        """Rotate each event in phi so that the leading jet sits at phi=0."""
        j1_phi = self.jets[:, 0].phi  # shape (N,)

        def shift_phi(arr: ak.Array) -> ak.Array:
            # ak.broadcast_arrays ensures the scalar-per-event angle
            # broadcasts correctly against jagged per-event arrays
            angle, shifted = ak.broadcast_arrays(-j1_phi, arr.phi)
            new_phi = (shifted + angle + np.pi) % (2 * np.pi) - np.pi
            return ak.with_field(arr, new_phi, "phi")

        return EventObjects(
            event_id  = self.event_id,
            jets      = shift_phi(self.jets),
            muons     = shift_phi(self.muons),
            electrons = shift_phi(self.electrons),
            met       = shift_phi(self.met),
            file_id   = self.file_id,
            event_info= self.event_info
        )

    def invert(self):
        """Invert all events in eta."""
        
        def invert_eta(arr: ak.Array) -> ak.Array:
            return ak.with_field(arr, -arr.eta, "eta")

        return EventObjects(
            event_id  = self.event_id,
            jets      = invert_eta(self.jets),
            muons     = invert_eta(self.muons),
            electrons = invert_eta(self.electrons),
            met       = invert_eta(self.met),
            file_id   = self.file_id,
            event_info= self.event_info
        )




def open_root_file(path: str, show_keys: bool = False, verbose: bool = False):
    """Open a ROOT file with uproot, optionally printing its top-level keys."""
    if verbose:
        print(f"Opening {path}")

    root_file = uproot.open(path)

    if show_keys:
        print(root_file.keys())

    return root_file


def make_four_momentum(
    pt: ak.Array,
    eta: ak.Array,
    phi: ak.Array,
    mass: ak.Array,
) -> ak.Array:
    """Construct a Momentum4D Awkward Array from pt, eta, phi, and mass."""
    return ak.zip(
        {
            "pt": pt,
            "eta": eta,
            "phi": phi,
            "mass": mass,
        },
        with_name="Momentum4D",
    )


def load_reco_objects(tree, verbose: bool = False) -> EventObjects:
    """Load reconstructed jets, muons, electrons, and MET from a Delphes TTree.
    Jets carry a ``btag`` field; leptons carry a ``charge`` field.
    """

    branches = [
        "Jet.PT",
        "Jet.Eta",
        "Jet.Phi",
        "Jet.Mass",
        "Jet.BTag",
        "Muon.PT",
        "Muon.Eta",
        "Muon.Phi",
        "Muon.Charge",
        "Electron.PT",
        "Electron.Eta",
        "Electron.Phi",
        "Electron.Charge",
        "MissingET.MET",
        "MissingET.Phi",
    ]

    if verbose: print("Loading reconstructed objects")

    arrays = tree.arrays(branches, library="ak")

    # Original TTree entry number: preserve this during event-level filtering.
    event_id = np.arange(tree.num_entries)

    jets = make_four_momentum(
        arrays["Jet.PT"],
        arrays["Jet.Eta"],
        arrays["Jet.Phi"],
        arrays["Jet.Mass"],
    )
    jets = ak.with_field(jets, arrays["Jet.BTag"], "btag")
    if verbose: print("Made Jets 4-momentum")

    muons = make_four_momentum(
        arrays["Muon.PT"],
        arrays["Muon.Eta"],
        arrays["Muon.Phi"],
        ak.full_like(arrays["Muon.PT"], MUON_MASS_GEV),
    )
    muons = ak.with_field(muons, arrays["Muon.Charge"], "charge")
    if verbose: print("Made Muons 4-momentum")

    electrons = make_four_momentum(
        arrays["Electron.PT"],
        arrays["Electron.Eta"],
        arrays["Electron.Phi"],
        ak.full_like(arrays["Electron.PT"], ELECTRON_MASS_GEV),
    )
    electrons = ak.with_field(
        electrons,
        arrays["Electron.Charge"],
        "charge",
    )
    if verbose: print("Made Electrons 4-momentum")

    met_pt = arrays["MissingET.MET"]
    met = make_four_momentum(
        pt=met_pt,
        eta=ak.zeros_like(met_pt),
        phi=arrays["MissingET.Phi"],
        mass=ak.zeros_like(met_pt),
    )
    if verbose: print("Made MET 4-momentum")

    return EventObjects(
        event_id=event_id,
        jets=jets,
        muons=muons,
        electrons=electrons,
        met=met
    )


def load_gen_objects(tree, verbose: bool = False, MET_is_neutrino: bool = False) -> EventObjects:
    """Load generator-level jets, muons, electrons, and MET from a Delphes TTree.
    Leptons are extracted from the Particle branch by PID (11/13).
    """
    branches = [
        "GenJet.PT",
        "GenJet.Eta",
        "GenJet.Phi",
        "GenJet.Mass",
        "GenJet.BTag",
        "Particle.PID",
        "Particle.PT",
        "Particle.Eta",
        "Particle.Phi",
        "Particle.Charge",
        "Particle.Status",
        "GenMissingET.MET",
        "GenMissingET.Phi",
    ]

    if verbose: print("Loading generator-level objects")

    arrays = tree.arrays(branches, library="ak")
    event_id = np.arange(tree.num_entries)

    gen_jets = make_four_momentum(
        arrays["GenJet.PT"],
        arrays["GenJet.Eta"],
        arrays["GenJet.Phi"],
        arrays["GenJet.Mass"],
    )
    gen_jets = ak.with_field(
        gen_jets,
        arrays["GenJet.BTag"],
        "btag",
    )
    if verbose: print("Made Jets 4-momentum")

    pid = arrays["Particle.PID"]
    status = arrays["Particle.Status"]

    electron_mask = (abs(pid) == 11) & (status == 1)
    muon_mask = (abs(pid) == 13) & (status == 1)

    gen_muons = make_four_momentum(
        arrays["Particle.PT"][muon_mask],
        arrays["Particle.Eta"][muon_mask],
        arrays["Particle.Phi"][muon_mask],
        ak.full_like(
            arrays["Particle.PT"][muon_mask],
            MUON_MASS_GEV,
        ),
    )
    gen_muons = ak.with_field(
        gen_muons,
        arrays["Particle.Charge"][muon_mask],
        "charge",
    )
    if verbose: print("Made Muons 4-momentum")

    gen_electrons = make_four_momentum(
        arrays["Particle.PT"][electron_mask],
        arrays["Particle.Eta"][electron_mask],
        arrays["Particle.Phi"][electron_mask],
        ak.full_like(
            arrays["Particle.PT"][electron_mask],
            ELECTRON_MASS_GEV,
        ),
    )
    gen_electrons = ak.with_field(
        gen_electrons,
        arrays["Particle.Charge"][electron_mask],
        "charge",
    )
    if verbose: print("Made Electrons 4-momentum")

    # Make the MET the actual neutrinos if requested, otherwise use the GenMissingET branch.
    if not MET_is_neutrino:
        gen_met = make_four_momentum(
            arrays["GenMissingET.MET"],
            ak.zeros_like(arrays["GenMissingET.MET"]),
            arrays["GenMissingET.Phi"],
            ak.zeros_like(arrays["GenMissingET.MET"]),
        )
        if verbose: print("Made MET 4-momentum from GenMissingET branch")
    else:
        neutrino_mask = ((abs(pid) == 12) | (abs(pid) == 14)) & (status == 1)
        nu = make_four_momentum(
            arrays["Particle.PT"][neutrino_mask],
            arrays["Particle.Eta"][neutrino_mask],
            arrays["Particle.Phi"][neutrino_mask],
            ak.zeros_like(arrays["Particle.PT"][neutrino_mask]),
        )

        nu_px = ak.sum(nu.px, axis=1)
        nu_py = ak.sum(nu.py, axis=1)

        gen_met = make_four_momentum(
            pt   = np.sqrt(nu_px**2 + nu_py**2),
            eta  = ak.zeros_like(nu_px),
            phi  = np.arctan2(nu_py, nu_px),
            mass = ak.zeros_like(nu_px),
        )

        if verbose: print("Made MET 4-momentum from neutrinos in Particle branch")

    return EventObjects(
        event_id=event_id,
        jets=gen_jets,
        muons=gen_muons,
        electrons=gen_electrons,
        met=gen_met
    )

def save_events(events: EventObjects, path: str) -> None:
    """Save an EventObjects to a Parquet file, including ``file_id`` if set."""
    data = {
        "event_id":  events.event_id,
        "jets":      events.jets,
        "muons":     events.muons,
        "electrons": events.electrons,
        "met":       events.met,
    }
    if events.file_id is not None:
        data["file_id"] = events.file_id
    if events.event_info is not None:
        data["event_info"] = events.event_info

    ak.to_parquet(ak.Array(data), path)


def load_events(path: str) -> EventObjects:
    """Load an EventObjects from a Parquet file saved by ``save_events``.
    Restores Momentum4D record types so that vector methods are available.
    """
    array = ak.from_parquet(path)

    def to_momentum4d(arr: ak.Array) -> ak.Array:
        return ak.with_parameter(arr, "__record__", "Momentum4D")

    file_id = np.asarray(array["file_id"]) if "file_id" in array.fields else None
    event_info = array["event_info"] if "event_info" in array.fields else None

    return EventObjects(
        event_id  = np.asarray(array["event_id"]),
        jets      = to_momentum4d(array["jets"]),
        muons     = to_momentum4d(array["muons"]),
        electrons = to_momentum4d(array["electrons"]),
        met       = to_momentum4d(array["met"]),
        file_id   = file_id,
        event_info= event_info,
    )

def load_multiple_events(DIR: str, max_files: Optional[int] = None) -> EventObjects:
    """ Load multiple EventObjects from Parquet files within DIR.
    """
    paths = sorted([f for f in os.listdir(DIR) if f.endswith(".parquet")])

    if max_files is not None:
        paths = paths[:max_files]

    events: Optional[EventObjects] = None

    for file in paths:
        loaded = load_events(path=os.path.join(DIR, file))
        if events is None:
            events = loaded
        else:
            events += loaded

    if events is None:
        raise ValueError(f"No parquet files found in {DIR}")

    return events


def match_events(
    event_1: EventObjects,
    event_2: EventObjects,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks selecting events present.
    Matches on (file_id, event_id) pairs. Returns (mask_1, mask_2).
    """
    assert event_1.file_id is not None, "event_1 has no file_id — combine files first"
    assert event_2.file_id is not None, "event_2 has no file_id — combine files first"

    keys_1 = np.stack([event_1.file_id,  event_1.event_id],  axis=1)
    keys_2 = np.stack([event_2.file_id, event_2.event_id], axis=1)

    keys_1_view = keys_1.view([("", keys_1.dtype)] * 2).ravel()
    keys_2_view = keys_2.view([("", keys_2.dtype)] * 2).ravel()

    common = np.intersect1d(keys_1_view, keys_2_view)

    mask_1 = np.isin(keys_1_view,  common)
    mask_2 = np.isin(keys_2_view, common)

    return mask_1, mask_2