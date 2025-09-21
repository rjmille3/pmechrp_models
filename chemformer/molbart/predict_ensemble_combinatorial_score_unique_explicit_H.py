import argparse
import os
import numpy as np
import pandas as pd
from collections import Counter
from rdkit import Chem

from molbart.models import Chemformer
import molbart.modules.util as util
from molbart.modules.tokenizer import ChemformerTokenizer

DEFAULT_BATCH_SIZE = 64
DEFAULT_NUM_BEAMS = 10
DEFAULT_NUM_UNIQUE_BEAMS = 10  # K for unique top-K

def canonicalize_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else ""

def get_atom_counts(smiles_string, include_h=True, ignore_elems=None):
    """
    Return element counts for a SMILES string.
    - include_h=True will make hydrogens explicit so implicit vs explicit
      is treated consistently.
    - ignore_elems lets you drop spectator ions/salts (e.g. {'Na','K','Cl'}).
    """
    mol = Chem.MolFromSmiles(smiles_string)
    if not mol:
        return -1
    if include_h:
        mol = Chem.AddHs(mol)
    else:
        mol = Chem.RemoveHs(mol)

    counts = Counter(a.GetSymbol() for a in mol.GetAtoms())
    if ignore_elems:
        for e in ignore_elems:
            counts.pop(e, None)
    return counts

def get_net_formal_charge(smiles_string):
    """
    Return the net formal charge for a SMILES string.
    """
    mol = Chem.MolFromSmiles(smiles_string)
    if not mol:
        return -1
    return sum(a.GetFormalCharge() for a in mol.GetAtoms())

def passes_constraints(smi, atom_counts_i, net_charge_i,
                       include_h=True, ignore_elems=None):
    if atom_counts_i == -1 or net_charge_i == -1:
        return True
    mol = Chem.MolFromSmiles(smi)
    if not mol:
        return False
    ac = get_atom_counts(smi, include_h=include_h, ignore_elems=ignore_elems)
    q = get_net_formal_charge(smi)
    return (ac == atom_counts_i) and (q == net_charge_i)

def load_models(args):
    with open(args.ensemble_path, "r") as f:
        model_paths = [line.strip() for line in f if line.strip()]

    model_args, data_args = util.get_chemformer_args(args)
    kwargs = {
        "vocabulary_path": args.vocabulary_path,
        "n_gpus": args.n_gpus,
        "model_args": model_args,
        "data_args": data_args,
        "n_beams": args.n_beams,      # decode with many beams
        "train_mode": "eval",
    }

    # Use simple_reaction_list so predict() uses the provided datamodule config
    return [Chemformer(**kwargs, datamodule_type="simple_reaction_list", model_path=mp)
            for mp in model_paths]

def process_predictions(models, dataset_part, reactants, n_unique_beams):
    """
    1) Run each model to get beams and log-likelihoods.
    2) Merge duplicates across ensemble by canonical SMILES, summing exp(log_lh).
    3) Take first K unique (K = n_unique_beams) by summed score (before constraints).
    4) Apply atom-balance and net-charge filter to those K (no refill).
    """
    # Reactant-derived constraints
    atom_counts = np.array([get_atom_counts(r.strip()) for r in reactants], dtype=object)
    formal_charge = np.array([get_net_formal_charge(r.strip()) for r in reactants], dtype=object)

    # Collect per-model beams
    predicted_smiles_list, log_lhs_list = [], []
    for model in models:
        sampled_smiles, log_lhs, _ = model.predict(dataset=dataset_part)
        # Ensure arrays for consistent concatenation: shape [N_examples, beams]
        predicted_smiles_list.append(np.asarray(sampled_smiles, dtype=object))
        log_lhs_list.append(np.asarray(log_lhs, dtype=object))

    # Concatenate along beam dimension -> shape [N, sum_beams]
    concatenated_predicted_smiles = np.concatenate(predicted_smiles_list, axis=1)
    concatenated_log_lhs = np.concatenate(log_lhs_list, axis=1)

    final_preds = []
    final_scores = []

    for i, preds in enumerate(concatenated_predicted_smiles):
        # 2) Merge duplicates across ensemble by canonical SMILES (do NOT filter yet)
        score_map = {}  # canon_smi -> summed likelihood
        for idx, p in enumerate(preds):
            canon_p = canonicalize_smiles(p)
            if not canon_p:
                continue
            # Sum exp(log-likelihood) across duplicates
            try:
                lh = float(np.exp(concatenated_log_lhs[i][idx]))
            except Exception:
                continue
            score_map[canon_p] = score_map.get(canon_p, 0.0) + lh

        if not score_map:
            final_preds.append([])
            final_scores.append([])
            continue

        
        ranked = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
        filtered = [(smi, sc) for smi, sc in ranked
                    if passes_constraints(smi, atom_counts[i], formal_charge[i])]
        filtered = filtered[:n_unique_beams]      # extract top K after filtering

        final_preds.append([s for s, _ in filtered])
        final_scores.append([float(s) for _, s in filtered])

    return final_preds, final_scores

def write_output(output_path, predictions, scores):
    with open(output_path, "w") as f:
        for pred, score in zip(predictions, scores):
            pred_str = "~".join(pred)
            score_str = "~".join(["{:.10f}".format(s) for s in score])
            f.write(f"{pred_str}\t{score_str}\n")

def main(args):
    # If user didn't set n_unique_beams, default to num_beams
    if args.n_unique_beams is None:
        args.n_unique_beams = args.n_beams

    models = load_models(args)
    with open(args.reactants_path, "r") as f:
        reactants = f.readlines()

    preds, scores = process_predictions(
        models=models,
        dataset_part=args.dataset_part,
        reactants=reactants,
        n_unique_beams=args.n_unique_beams,
    )
    write_output(args.products_path, preds, scores)
    print(f"Predictions saved to {args.products_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reactants_path")
    parser.add_argument("--products_path")
    parser.add_argument("--ensemble_path")
    parser.add_argument("--dataset_part", choices=["full", "train", "val", "test"], default="full")
    parser.add_argument("--vocabulary_path", default=util.DEFAULT_VOCAB_PATH)
    parser.add_argument("--task", choices=["forward_prediction", "backward_prediction", "mol_opt"], default="forward_prediction")
    parser.add_argument("--model_type", choices=["bart", "unified"], default=util.DEFAULT_MODEL)

    # Decoding controls
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--n_beams", type=int, default=DEFAULT_NUM_BEAMS,
                        help="Beams per model to decode (generation budget).")
    parser.add_argument("--n_unique_beams", type=int, default=None,
                        help="K unique predictions to keep BEFORE filtering (default = n_beams).")

    # System
    parser.add_argument("--n_gpus", type=int, default=util.DEFAULT_GPUS)

    args = parser.parse_args()
    main(args)
