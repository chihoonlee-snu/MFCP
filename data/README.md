# KuaiRec data for Figure 1

Figure 1 measures coverage and interval length for the male-minus-female mean watch ratio on Medical Care videos among users aged 41 or older. Download `KuaiRec.zip` from the [KuaiRec 2.0 release](https://zenodo.org/records/18164998). The archive MD5 is `261550d472c48eff4990fb13c0e5bcf7`.

Place these files at the paths below, relative to the repository root.

```text
data/KuaiRec/KuaiRec 2.0/data/
├── small_matrix.csv
├── user_features_raw.csv
└── kuairec_caption_category.csv
```

From the repository root, run

```bash
python src/run_experiment.py configs/real_data.json
```

The runner constructs the 1,405 × 55 Health-category matrix, fills its 258 originally missing watch ratios with zero, and clips entries to the range [0, 10]. It caches the prepared data in `data/kuairec_health_cache.npz`. With the supplied configuration, the workbook and plots are written under `results/real_data/homogeneous_p0p98/`.

Please cite Gao et al. (CIKM 2022) when using KuaiRec and follow the terms distributed with the dataset.
