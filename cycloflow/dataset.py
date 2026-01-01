"""Training data: one example per kept reference conformer (Appendix C.4)."""
import pickle

import torch

from cycloflow.flow_model import make_fa_data


def pad_by_ptr(flat, ptr, maxN, fill=0.0):
    """[atoms, ...] of a PyG batch -> [B, maxN, ...], padded with `fill`."""
    B = ptr.numel() - 1
    out = flat.new_full((B, maxN) + flat.shape[1:], fill)
    counts = ptr[1:] - ptr[:-1]
    g = torch.repeat_interleave(torch.arange(B, device=flat.device), counts)
    loc = torch.arange(flat.shape[0], device=flat.device) - ptr[g]
    out[g, loc] = flat
    return out


class FADS(torch.utils.data.Dataset):
    def __init__(self, path, stage2=False):
        self.mols = pickle.load(open(path, "rb"))
        self.stage2 = stage2
        self.index = []
        for mi, m in enumerate(self.mols):
            for ci in range(m["seed"].shape[0]):
                self.index.append((mi, ci))
    def __len__(self): return len(self.index)
    def __getitem__(self, k):
        mi, ci = self.index[k]
        return make_fa_data(self.mols[mi], ci, stage2=self.stage2)
