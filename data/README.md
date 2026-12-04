# Data

No raw or derived data are committed to this package. Download the official
[KuaiRec 2.0 release](https://zenodo.org/records/18164998), whose archive is
listed as `KuaiRec.zip` with MD5 `261550d472c48eff4990fb13c0e5bcf7`, and extract
the required files into this layout:

```text
data/
  KuaiRec/
    KuaiRec 2.0/
      data/
        small_matrix.csv
        user_features_raw.csv
        kuairec_caption_category.csv
```

The real-data runner automatically creates the derived
`kuairec_health_cache.npz` file in this directory. It is a cache only and is
excluded from the submission package. The KuaiRec source data and its license
are not redistributed here.
