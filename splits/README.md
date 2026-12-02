# Splits

`splits_v1.csv` is the fixed photo-grouped split used for all experiments: 70 % train, 10 % validation and 20 % test within each dataset, drawn with seed 42 over whole source-photo groups. Columns: `dataset`, `name`, `group_id`, `split`, `height`, `width`, `crack_px`, `crack_frac`.

The notebook regenerates the same split from the downloaded datasets. This file lets others check or reuse it directly.
