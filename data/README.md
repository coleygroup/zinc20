# Data

Tranche URL lists from the ZINC20 tranche browser (https://zinc20.docking.org/tranches/home/),
used by `000_download_smi.sh` and `010_download_sdf.sh`.

## `ZINC-downloader-3D-smi-20260325.uri`
4,500 `.smi` URLs, downloaded on 2026-03-25 with these settings:
3D, reactivity Standard, purchasability Wait OK, pH Reference (dominant protomer at pH 7.4),
charge −1, 0 and +1. 4,310 URLs resolve.
`000` keeps only reactivity A/B/C (Clean), which leaves 3,208 tranches and 500,826,767 molecules.

## `ZINC-downloader-3D-sdf.gz.uri`
`.sdf.gz` shard URLs for the same tranches: 3D, reactivity Clean, purchasability Wait OK,
pH Reference, charge −1, 0 and +1. This list is the browser export with two corrections:

- DCADRN shards use 4-letter suffixes (`.xaaa` … `.xceq`), and these were added by hand
  (about 800 files).
- DCADRO entries past `.xcj` were removed, because those shards do not exist.

10,750 URLs, of which 72 return 404. Missing shards are recorded and skipped.
CAACRO, DCACRM, DCBCRN and DCCCRM are in the browser export but return 404.
