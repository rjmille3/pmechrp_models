""" Module containing classes for loading molecular data"""
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
from rdkit import Chem

from molbart.modules.data.base import SimpleMolListDataModule


class ChemblDataModule(SimpleMolListDataModule):
    """
    DataModule for Chembl dataset.

    The molecules and the lengths of the sequences
    are loaded from a pickled DataFrame
    """

    def _load_all_data(self) -> None:
        df = pd.read_pickle(self.dataset_path)
        self._all_data = {
            "molecules": df["molecules"].tolist(),
            "lengths": df["lengths"].tolist(),
        }
        self._set_split_indices_from_dataframe(df)

    def _transform_batch(
        self, batch: List[Dict[str, Any]], train: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
        smiles_batch = [
            {"smiles": Chem.MolToSmiles(item["molecules"])} for item in batch
        ]
        return super()._transform_batch(smiles_batch, train)


class ZincDataModule(SimpleMolListDataModule):
    """
    DataModule for Zinc dataset.

    The molecules are read as SMILES from a number of
    csv files.
    """

    def _load_all_data(self) -> None:
        import re

        path = Path(self.dataset_path)
        if path.is_dir():
            dfs = [pd.read_csv(filename) for filename in path.iterdir()]
            df = pd.concat(dfs, ignore_index=True, copy=False)
        else:
            df = pd.read_csv(path)
        self._all_data = {"smiles": df["smiles"].tolist()}

        ion_pattern = r'\[(\d+)?([A-GI-z]+)(@|@@)?(H(?:\d+)?)?([\-\+](?:\d+)?)?\]'

        def my_replace(match):
            num_charged_h = (int(match.group(4)[1:]) if match.group(4)[1:] else 1) if match.group(4) else 0
            sign = match.group(5)[0] if match.group(5) else ''
            charge = (int(match.group(5)[1:]) if match.group(5)[1:] else 1) if match.group(5) else 0

            element = match.group(2).capitalize() if match.group(2).capitalize() in {'B', 'C', 'N', 'O', 'P', 'S', 'F',
                                                                                     'Cl', 'Br', 'I'} \
                else '[' + match.group(2) + ']'

            aromatic = int(match.group(2).islower())
            counterclockwise = int(match.group(3) == '@')
            clockwise = int(match.group(4) == '@@')
            isotope = 1 if match.group(1) else 0

            return element + \
                ('<p>' if sign == '+' else '<m>') * charge + \
                '<aro>' * aromatic + \
                '<add_h>' * num_charged_h + \
                '<clockwise>' * clockwise + \
                '<counterclockwise>' * counterclockwise + \
                '<isotope>' * isotope

        for i, smi in enumerate(self._all_data['smiles']):
            self._all_data['smiles'][i] = re.sub(ion_pattern, my_replace, smi)

        self._set_split_indices_from_dataframe(df)
