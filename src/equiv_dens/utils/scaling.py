import torch
import torch.nn as nn
import numpy as np


class UnitConversion(nn.Module):
    """Helper class for unit conversions"""

    def __init__(self, en_conversion_func=nn.Identity,
                 dist_conversion_func=nn.Identity):
        super().__init__()
        self.en_conversion_func = en_conversion_func
        self.dist_conversion_func = dist_conversion_func

    def forward(self, atoms):
        atoms['positions'] = self.dist_conversion_func(atoms['positions'])
        if 'energy' in atoms.keys():
            atoms['energy'] = self.en_conversion_func(atoms['energy'])
        if 'forces' in atoms.keys():
            atoms['forces'] = self.en_conversion_func(atoms['forces']) / self.dist_conversion_func(1)

        return atoms


class VarianceScaling(nn.Module):
    """Rescale energies and forces by training-set force std (stored as a checkpoint buffer)."""

    def __init__(self, x=None):
        super().__init__()
        std = 1.0 if x is None else float(np.std(x))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.get_default_dtype()))

    def forward(self, atoms):
        if 'energy' in atoms.keys():
            atoms['energy'] = atoms['energy'] / self.std
        if 'forces' in atoms.keys():
            atoms['forces'] = atoms['forces'] / self.std

        return atoms

    def transform_back(self, atoms):
        if 'energy' in atoms.keys():
            atoms['energy'] = atoms['energy'] * self.std
        if 'forces' in atoms.keys():
            atoms['forces'] = atoms['forces'] * self.std

        return atoms
