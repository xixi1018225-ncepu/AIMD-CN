# AIMD-CN: Attack-Aware Intelligent Deception at the Microservice Level for Cloud-Native Applications

This repository provides the official implementation of the decoy allocation method proposed in our paper “AIMD-CN: Attack-Aware Intelligent Deception at the Microservice Level for Cloud-Native Applications.” The method integrates temporal graph networks (TGN) for attack awareness and adaptive decoy deployment, and is implemented in Python 3.11 with PyTorch.

Pipeline
-
![image]([https://github.com/user-attachments/assets/b774427c-666f-410a-aac9-530b8c4ffc44)](https://github.com/xixi1018225-ncepu/AIMD-CN/edit/main/TGN_.pdf).



## Reproducibilty Statement
This repository is released for academic review and reproducibility of core results. To avoid disclosing sensitive information and due to third-party licensing constraints, we do not release the raw dataset at this stage. We provide:

* Trained checkpoints under `saved_models/…` and a frozen evaluation pack (`frozen_eval_pack.npz`) to reproduce the main metrics and Top-K rankings without the dataset;

* Minimal runnable code (including frozen-eval scripts) for offline evaluation.

The full implementation and dataset will be released after paper acceptance. 

## Reproducibility
Use `train_supervised2.py --frozen_npz <pack.npz>` to perform frozen evaluation and reproduce AUC / F1 and Top-K：
```{bash}
python train_supervised2.py -d microservice --prefix run1 --frozen_npz frozen_eval_pack.npz --use_memory
```
We also provide training logs and the best decoder checkpoint for side-by-side comparison.

After the dataset is released, users can also perform full training and parameter tuning using:

```{bash}
python train_supervised2.py -d microservice --prefix run1 --use_validation --use_memory
```
This enables end-to-end training and evaluation on the complete dataset for deeper analysis.


