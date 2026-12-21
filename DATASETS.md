# Dataset inventory and provenance

No raw dataset is distributed in this repository. `data/acquisition.json` records actual downloaded bytes, URLs, timestamps and SHA-256 digests. Checksums establish the tested bytes, not independent publisher authenticity. Public mirrors are not labelled official hosts.

## NSL-KDD — primary reproduction
Original publisher: Canadian Institute for Cybersecurity, UNB. Original page: https://www.unb.ca/cic/datasets/nsl.html (returned no usable extracted content during this run). Public mirror explicitly referenced by the supplied guide: https://github.com/defcom17/NSL_KDD . Acquisition script uses raw files from that repository. Citation: Tavallaee, Bagheri, Lu and Ghorbani, IEEE CISDA 2009, “A detailed analysis of the KDD CUP 99 data set.” No explicit permissive redistribution license was established; source data remain excluded.

125,973 training and 22,544 official test records. Each raw line has 41 input features + attack-type label + difficulty (43 fields). Exactly 3 categorical features: protocol_type, service, flag; 38 numeric. Difficulty, label, binary target and derived family are never input features. Full column list and all attack-family mappings are in nid_svm.py. All labels must map; missing/nonfinite numeric values fail validation. Training-only one-hot encoder handles unknown categories as zero blocks; numeric StandardScaler is training-only. No oversampling, replication or synthetic training rows. Normal is binary 0; all attacks are 1. Four attack families are DoS, Probe, R2L, U2R. Test contains 17 novel attack types, 3,750 rows.

## Acquisition

Run `python download_data.py --dataset nsl`. Only NSL-KDD is required by this manuscript. Additional datasets in earlier local project work are outside this repository's experimental claims.
