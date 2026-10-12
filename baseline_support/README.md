# Supplemental baseline source

These files were copied from `/app/hzj/liujianjian/ljj-2-paper` on 2026-10-12 because the archived standalone baseline weights depend on them. They supplement paper1; they are not a copy of the paper2 manuscript or its main method.

- `exp_code_ljj/`: dialogue-SFT, ISR-SFT, SimDPO and their common reproduction code.
- `baseline5_latentRATT/`: adapted LatentRATT model, attention layer source, numerical checks and stage checkpoint loading.
- `native/`: the saved 192-scenario runner variant and its data adapter. Relative links provide its shared `latent_model` and `numerical_checks` imports.

Original training and dataset paths are recorded in the released `run_config.json` files. Adjust dataset/model paths when running on another server. LatentRATT must load both the final `adapter/` directory and its sibling `attention.pt`; optimizer state is excluded. The Qwen SFT and RL LoRA tensors are identical in this snapshot, so their attention weights and training metadata remain separate.

For external baseline datasets, original source hashes and locations are retained; paper2 training datasets are not copied into the paper1 repository. Full upstream attribution remains in `baseline5_latentRATT/upstream_R3` and the original README files.
