# HRFlowNet

HRFlowNet is a reaction-driven GFlowNet for molecular generation. To select a building block, its policy first chooses a reaction, then a cluster associated with a reactant role, and finally a building block within that cluster. The paper evaluates this policy on five docking targets using a library of 1.49 million building blocks and 71 reaction templates.

## Installation

```bash
conda env create -f docs/environment.yml
conda activate hrflownet
```

## Prepare the building-block library

The paper used the December 2025 Building Blocks Stock snapshot of the Enamine Comprehensive Catalog (1,664,472 entries before filtering). Supply a local SDF or CSV file and replace `/data/blocks.sdf` with its path. For CSV input, the default structure column is `SMILES`.

```bash
python prepare_data.py --input /data/blocks.sdf \
  --templates assets/reaction_templates.txt --output outputs/dataset \
  --limit all --max-cluster-size 1500
```

The 71 reaction templates used in the paper are included in `assets/reaction_templates.txt`. They are adapted from SynFlowNet. [SynFlowNet paper](https://openreview.net/forum?id=kjcBA2I2My) · [Original template collection](https://github.com/mirunacrt/synflownet/blob/574f1e148f42e0c79877318fa9d84d2552cf5025/src/synflownet/data/templates/hb.txt)

## Prepare the docking targets

Download **Full data** from LIT-PCBA and cite Tran-Nguyen et al. (2020) when using the dataset. For each target, use the receptor and reference ligand from the same PDB entry. [LIT-PCBA download](https://drugdesign.unistra.fr/LIT-PCBA/) · [Dataset paper](https://doi.org/10.1021/acs.jcim.0c00155)

| HRFlowNet target | LIT-PCBA directory | PDB ID |
| --- | --- | --- |
| ADRB2 | `ADRB2/` | 4LDO |
| ALDH1 | `ALDH1/` | 5L2M |
| ESR_ago | `ESR1_ago/` | 2P15 |
| ESR_antago | `ESR1_ant/` | 2IOK |
| FEN1 | `FEN1/` | 5FV7 |

Convert the receptor to PDB and keep the reference ligand in MOL2 format. The paper used Open Babel 3.1.0 for receptor conversion. In the example below, set `src` to the extracted `ADRB2/` directory.

```bash
src=/path/to/extracted/ADRB2
mkdir -p assets/targets/ADRB2
obabel -imol2 "$src/4ldo_protein.mol2" -opdb -O assets/targets/ADRB2/protein.pdb
cp "$src/4ldo_ligand.mol2" assets/targets/ADRB2/ligand.mol2
```

For another target, use its archive directory and lowercase PDB ID from the table. Save the files as `protein.pdb` and `ligand.mol2` under `assets/targets/<HRFlowNet target>/`.

## Train on ADRB2

This example runs one seed for 1,000 updates with 64 trajectories per batch. It uses the paper's uniform backward correction, reaction-depth discount of 0.6, and Dirichlet(0.5, 0.5) weights for the QED and docking objectives.

```bash
python train.py --config configs/train_uniform.json --data-root outputs/dataset \
  --target configs/targets/ADRB2.json --step-decay 0.6 --set conditions.dirichlet_alpha=0.5 \
  --seed 1 --iterations 1000 --batch-size 64 --device cuda:0 \
  --output outputs/runs/ADRB2_uniform_seed1
```

Training writes per-update metrics to `outputs/runs/ADRB2_uniform_seed1/logs/metrics.csv`.

## Citation

If you use HRFlowNet in your research, please cite our paper:

```bibtex
@inproceedings{zhao2027hrflownet,
  title     = {{HRFlowNet}: Hierarchical Reaction-Driven {GFlowNet} for Million-Scale Building-Block Libraries},
  author    = {Zhao, Kai and Yu, Haiyang and Wang, Renjie and Wu, Guodong and Su, Xinxin and Yi, Jiacai and Chen, JunYuan and Song, Yidong and Zhao, Yunxiang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {To appear}
}
```
## License

HRFlowNet is based on [torchgfn](https://github.com/GFNOrg/torchgfn) and includes substantial modifications and restructuring. The HRFlowNet code is distributed under the [Apache License 2.0](LICENSE).
