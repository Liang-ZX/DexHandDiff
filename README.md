# DexHandDiff: Interaction-aware Diffusion Planning for Adaptive Dexterous Manipulation (Formerly: DexDiffuser)

This is a part of the official PyTorch implementation of paper:

> ### [DexHandDiff: Interaction-aware Diffusion Planning for Adaptive Dexterous Manipulation](https://openaccess.thecvf.com/content/CVPR2025/papers/Liang_DexHandDiff_Interaction-aware_Diffusion_Planning_for_Adaptive_Dexterous_Manipulation_CVPR_2025_paper.pdf)
> Zhixuan Liang, Yao Mu, Yixiao Wang, Tianxing Chen, Wenqi Shao, Wei Zhan, Masayoshi Tomizuka, Ping Luo, Mingyu Ding
>
> CVPR 2025
>
> [Project Page](https://dexdiffuser.github.io/) | [Paper](https://arxiv.org/abs/2411.18562)

Strongly suggest to enter the project page to see our demos.

### Framework of DexHandDiff

![framework](assets/framework.png)

DexHandDiff employs joint state-action diffusion with interaction-aware guidance. Before interaction (top middle), guidance aligns the hand to the object contact point. Upon contact (bottom middle), additional guidance steers both hand and object states towards the goal (“&” means state concatenation at input level), enforcing physical constraints and avoiding ghost states. A learned dynamics model further ensures consistency between states and actions. Our DexHandDiff utilizes extended behavior model to aggregate multiple condition terms to guide the diffusion process.

### Citation

```bibtex
@InProceedings{Liang_2025_CVPR,
    author    = {Liang, Zhixuan and Mu, Yao and Wang, Yixiao and Chen, Tianxing and Shao, Wenqi and Zhan, Wei and Tomizuka, Masayoshi and Luo, Ping and Ding, Mingyu},
    title     = {DexHandDiff: Interaction-aware Diffusion Planning for Adaptive Dexterous Manipulation},
    booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {1745-1755}
}
```


### Acknowledgements

The diffusion model implementation is based on Michael Janner's [diffuser](https://github.com/jannerm/diffuser) repo.
