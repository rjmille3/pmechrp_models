import pickle
from rdkit import Chem

import argparse


def main(args):
    with open(args.reactants_path, 'r') as f:
        reactants = f.read().replace(' ', '').split('\n')

    with open(args.products_path, 'r') as f:
        products = f.read().replace(' ', '').split('\n')

    with open(args.preds_path, "r") as f:
        # output = pickle.load(f)
        output = [
            [i.strip() for i in line.split('~')] + [''] * (4 - line.count('~'))
            for line in f
        ]
    print(output[-5])
    preds_n = [[x[i] if i < len(x) else '' for x in output] for i in range(5)]
    print(preds_n[0][-1])
    # print(*preds_n[0][:10], sep='\n')

    top_n = dict()

    valid_i = []
    invalid_i = []

    for src, tgt, *predictions in zip(
            reactants,
            products,
            *preds_n):

        src_mol = Chem.MolFromSmiles(src)
        src_can_smi = Chem.MolToSmiles(src_mol, canonical=True) if src_mol else None

        tgt_mol = Chem.MolFromSmiles(tgt)
        tgt_can_smi = Chem.MolToSmiles(tgt_mol, canonical=True) if tgt_mol else None

        print(predictions)
        pred_mols = [Chem.MolFromSmiles(p) for p in predictions]
        pred_can_smis = [Chem.MolToSmiles(p_mol, canonical=True) if p_mol else None for p_mol in pred_mols]

        print(src_can_smi, pred_can_smis[0], tgt_can_smi, tgt, sep='\n')
        print('='*30)

        for i, p_smi in enumerate(pred_can_smis):
            if p_smi and p_smi == tgt_can_smi:
                top_n.setdefault(i, []).append([p_smi, tgt_can_smi])
                break

        else:
            if any(pred_can_smis):
                valid_i.append([next(smi for smi in pred_can_smis if smi is not None), tgt_can_smi])
            else:
                invalid_i.append([predictions[0], tgt_can_smi])

    print(output[-5])
    print(top_n[0])

    print(f"T_12345_VI: {len(products)}: {' '.join(str(len(top_n[i])) for i in sorted(top_n.keys()))} | {len(valid_i)} {len(invalid_i)}")

    i = 4

    pred, tgt = valid_i[i]
    print(pred, tgt, sep='\n')

    # with open(args.output_path, 'wb+') as f:
    #     pickle.dump([top_n, valid_i, invalid_i], f, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_path", help="The path and filename of the output file to record accuracy results"
    )
    parser.add_argument(
        "--preds_path", help="The path and filename of the predictions file to use"
    )
    parser.add_argument(
        "--reactants_path", help="The path and filename of the reactants file to use"
    )
    parser.add_argument(
        "--products_path", help="The path and filename of the products file to use"
    )
    args = parser.parse_args()
    main(args)
