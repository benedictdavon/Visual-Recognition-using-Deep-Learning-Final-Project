# Kaggle Kernel Package

This folder is the local source package for pushing the submission notebook with
the Kaggle CLI.

Before pushing, create or update the Kaggle Dataset referenced by
`kernel-metadata.json`:

```text
davonmartono/hubmap-final-project-assets
```

That dataset should contain the repo assets needed by the notebook:

```text
tools/
custom_modules/
hubmap_modules/
final_configs/
final_ckpth/
```

Then push this kernel folder with:

```bash
kaggle kernels push -p kaggle_kernel --accelerator gpu
```

