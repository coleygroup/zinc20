# ZINC20 GFN2-xTB dataset

This workflow builds a non-redundant set of about 100M drug-like 3D molecules from ZINC20.
Each molecule has a GFN2-xTB-optimised geometry (implicit water) and xTB partial charges. The
workflow covers everything from download to the final HDF5 files and is written for a SLURM
cluster.

```
ZINC20 3D SMILES + SDF, reactivity A/B/C          500,826,767
  └ property filter on SMILES (040)               433,321,618
     └ has a ZINC20 3D conformer (050)            377,765,575
        └ BitBIRCH, one member per cluster (090)   ~103.9M
           └ test set held out (120)
              └ template charge repair + GFN2-xTB (150)
                 └ property filter on 3D molblocks (160)   ~101.2M
                    └ packed release copy (170), lossless, ~5x smaller
                       └ bundled into 10 tars for upload (180)
```
The counts are from the released build.

## Setup

```bash
conda env create -f environment.yml
conda activate zinc20
pip install -e .
```

1. Edit `config.env`. Usually only `WORK_DIR` needs to change. Every path and threshold lives
   there, and every script sources it.
2. Run every script **from the repository root**, with the environment active. `sbatch`
   passes the environment on to the job.
3. The scripts set only resources (time, memory, CPUs, array size). Give partition and account
   on the command line (`sbatch -p <partition> -A <account> NNN_*.sh`) or through
   `SBATCH_PARTITION` / `SBATCH_ACCOUNT`. Logs go to `logs/`.
4. Array scripts have a `NUM_TASKS` that must match their `#SBATCH --array` line.

## Pipeline

Run each step after the previous one has finished. Most steps can be resumed: submitting the
same script again skips work that is already done.

| Step | Script | What it does | Main output (`config.env`) |
|---|---|---|---|
| 000 | `000_download_smi.sh` | Download the 3D `.smi` tranches (A/B/C) | `SMI_DIR` |
| 010 | `010_download_sdf.sh` | Download the 3D `.sdf.gz` shards (~1 TB) | `SDF_DIR` |
| 020 | `020_build_sdf_index.sh` | Index the SDF records: ZINC ID → SDF file (array) | `INDEX_PARTIAL_DIR` |
| 030 | `030_merge_sdf_index.sh` | Merge the partial indexes | `MASTER_INDEX` |
| 040 | `040_property_filter_smiles.sh` | Global SMILES list, then the property filter on the SMILES | `SMI_LIST`, `PROPERTY_KEEP_IDS` |
| 050 | `050_intersect_sdf_ids.sh` | Keep IDs that have a 3D conformer | `INTERSECT_IDS` |
| 060 | `060_filter_smiles.sh` | Write `.smi` files restricted to those IDs (array) | `FILTERED_SMI_DIR` |
| 070 | `070_fingerprints.sh` | Clustering index order, then ECFP4 fingerprints (`bb`) | `FILTERED_SMI_LIST`, `FPS_DIR` |
| 080 | `080_cluster.sh` | BitBIRCH multiround clustering, threshold 0.65 | `CLUSTER_DIR/clusters.pkl` |
| 090 | `090_extract_representatives.sh` | One random member per cluster (`SEED`) | `REPRESENTATIVES` |
| 100 | `100_make_filter_plan.sh` | Which records to take from which raw SDF | `PLAN_MANIFEST` |
| 110 | `110_extract_sdfs.sh` | Copy the representative SDF records (array) | `REP_SDF_DIR` |
| 120 | `120_sample_test_set.sh` | 1000-molecule test set, stratified by charge | `TEST_SDF`, `TEST_IDS` |
| 130 | `130_subset_test_set.sh` | 300-molecule subset: diverse, uniform in MW (`bash`) | `TEST_SUBSET_SDF` |
| 140 | `140_build_relax_manifest.sh` | Sorted list of representative SDFs (`bash`) | `RELAX_MANIFEST` |
| 150 | `150_relax_xtb.sh` | Template charge repair, then GFN2-xTB optimisation and charges (array) | `XTB_DIR/hdf5` |
| 160 | `160_postfilter.sh` | Same property filter on the relaxed molblocks (array, then `merge`) | `POSTFILTER_DIR/hdf5` |
| 170 | `170_pack_release.sh` | Lossless compact copy for distribution (array, then `summary`) | `RELEASE_DIR` |
| 180 | `180_bundle_release.sh` | Bundle the release files into 10 tars + checksums (array, then `summary`) | `RELEASE_TAR_DIR` |

`POSTFILTER_DIR/hdf5/molblock_charges_NNN.h5` is the final dataset. `RELEASE_DIR` holds the
same data in the smaller format that is distributed (see [Release format](#release-format-170)),
and `RELEASE_TAR_DIR` holds exactly the files that are uploaded.

### Filters (040 and 160)
- Net formal charge in {−1, 0, +1}
- Rings of at most 7 atoms
- At most 7 rotatable bonds
- No Si, P or I
- No PAINS alert
- MW ≤ 750 Da
- Crippen logP ≤ 7
- QED ≥ 0.2

Step 040 applies them to the ZINC SMILES. Step 160 applies them again to the 3D structure that
went into xTB, so the final data meets every constraint even where the protomer of the SDF
differs from the SMILES.

### Charge assignment (120 and 150)
ZINC20 SDFs (written by OpenBabel) keep correct coordinates and all hydrogens, but they often
lose formal charges. Some groups also lose bond orders:
- S=O in sulfonates and sulfates
- P=O
- ring bonds in aromatic N-oxides

Inferring charges from valence alone then gives wrong total charges, e.g. −3 sulfonates and
radical N-oxide anions. Steps 120 and 150 therefore use `zinc20.template_repair`
(`--smiles-dir`):

1. If the SDF and the ZINC reference SMILES have the same atoms, H count and connectivity, the
   bond orders and formal charges are copied from the SMILES onto the SDF graph. The SDF
   coordinates are kept.
2. Otherwise (a different protomer or tautomer in the SDF), the charges are inferred from
   valence, and any S/P group that has lost its bond orders is rejected.
3. Every result must pass these checks, or the molecule is rejected:
   - RDKit sanitises it.
   - No atom has implicit hydrogens.
   - It is closed-shell.
   - Its net charge equals the charge encoded in the tranche name.

xTB then runs with the total charge of that validated structure. The test set goes through the
same repair, so test and training molecules get identical structure assignment.

### Output format
One HDF5 file per 150 array task:

| Dataset | Content |
|---|---|
| `/molblocks` | UTF-8 V2000 molblocks with explicit H; the title line is the ZINC ID; optimised coordinates |
| `/charges` | float32 `(n_mol, max_atoms)`, GFN2-xTB partial charges in molblock atom order, zero-padded |
| `/charges_lengths` | int32 atom count per molecule |
| attrs | `n_molecules`, `max_atoms` |

`XTB_DIR/failed_zinc_ids.txt` lists molecules that were rejected or where xTB failed.
`FINAL_KEEP_IDS` lists the IDs in the final dataset.

### Release format (170)
HDF5 filters do not apply to variable-length strings. Only the pointers to the strings are
compressed, so `/molblocks` is stored as raw text and makes up ~96% of each 150/160 file.
Step 170 writes the same data with the molblocks as one compressed byte buffer,
which is about 5× smaller (409 GB → 81.5 GB, i.e. 381 → 76 GiB, for the dataset released on Zenodo):

| Dataset | Content |
|---|---|
| `/molblock_bytes` | uint8, UTF-8 molblock text back to back; gzip-9, 1 MiB chunks |
| `/molblock_offsets` | int64 `(n_mol + 1,)`; molblock `i` is `molblock_bytes[off[i]:off[i+1]]` |
| `/charges`, `/charges_lengths` | as above, values unchanged |
| attrs | as above, plus `format = "molblock_bytes_v1"` |

Step 180 groups these files into 10 uncompressed tars, because Zenodo allows at most 100
files per record. The tars are not compressed again, since the HDF5s are already compressed
inside.

### Using the released files
The Zenodo record holds 10 tars (`zinc20_xtb_molblock_charges_AAA-BBB.tar`, 7–9 GB each,
81.5 GB in total) and `zinc20_checksums.zip`, which unzips to a `zinc20_checksums/` folder
holding `TAR_MD5SUMS.txt` (one checksum per tar) and `MD5SUMS.txt` (one checksum per HDF5
file).

1. Check the downloads and extract them. Each tar holds a run of `molblock_charges_NNN.h5`
   files with no directory, so extract them into a folder of their own. Run these commands
   from the folder that holds the downloaded tars and `zinc20_checksums.zip`:
   ```bash
   unzip zinc20_checksums.zip
   md5sum -c zinc20_checksums/TAR_MD5SUMS.txt
   mkdir -p release
   for t in zinc20_xtb_molblock_charges_*.tar; do tar -xf "$t" -C release; done
   (cd release && md5sum -c ../zinc20_checksums/MD5SUMS.txt)
   ```
   You can delete each tar once it has been extracted. To get one file only, name it:
   `tar -xf zinc20_xtb_molblock_charges_000-009.tar -C release molblock_charges_003.h5`.

2. Then either read the release files directly, or convert them back to the 150/160 layout.

   **Read directly.** Any molecule can be read without decompressing the rest of the file,
   because only the 1 MiB chunks that hold its bytes are read:
   ```python
   import h5py
   with h5py.File("release/molblock_charges_000.h5") as f:
       off = f["molblock_offsets"][:]
       i = 42
       molblock = f["molblock_bytes"][off[i]:off[i + 1]].tobytes().decode("utf-8")
       charges = f["charges"][i, : f["charges_lengths"][i]]
   ```

   **Convert back** to `/molblocks` as variable-length strings, the layout that readers of the
   150/160 files expect (ShEPhERD-2 training uses this one). It needs this package
   (`pip install -e .`, or just h5py and numpy to run `python zinc20/pack_hdf5.py unpack ...`)
   and about 5× the disk space (~410 GB):
   ```bash
   mkdir -p unpacked
   for f in release/molblock_charges_*.h5; do
       python -m zinc20.pack_hdf5 unpack --src "$f" --dst "unpacked/$(basename "$f")"
   done
   ```
   Each file is checked row by row against its source before it is written The files are independent,
   so they can also be converted in parallel, e.g. with `xargs -P` or a SLURM array.

## Package (`zinc20/`)

| Module | Used by |
|---|---|
| `download.py` | 000, 010 |
| `build_index.py`, `merge_index.py` | 020, 030 |
| `make_smi_list.py` | 040, 070 |
| `property_filter_smiles.py` | 040 (its property definitions are shared with 160) |
| `extract_sdf_ids.py`, `intersect_ids.py` | 050 |
| `filter_smiles.py` | 060 |
| `extract_representatives.py` | 090 |
| `make_filter_plan.py`, `filter_sdf.py` | 100, 110 |
| `sample_test_set.py`, `subset_test_set.py` | 120, 130 |
| `template_repair.py`, `charge_repair.py` | 120, 150 |
| `relax_charges.py` | 150 |
| `property_filter_hdf5.py` | 160 |
| `pack_hdf5.py` | 170 (`pack`), and `unpack` for users of the released files |
| `chunking.py`, `reactivity.py`, `mw_logp.py`, `build_zinc_id_index.py` | shared helpers |

Inputs: `data/` holds the tranche URL lists used for the download (see `data/README.md`).

## Compute (released build)
| Step | Time |
|---|---|
| 040 | ~19 h on 64 CPUs |
| 080 | ~8.5 h on one 64-CPU node (768 GB requested) |
| 150 | ~1,730 node-hours on 48-CPU nodes (~13 days of wall time) |
| 160 | ~30 min |
| 170 | ~1 min per 400 MB of input, one CPU per file (gzip-9) |
| 180 | ~10 min (one CPU per tar) |

## Zenodo dataset files
The released files did not come from one forward run of this workflow. They were built in two
stages:
1. The whole set was relaxed with valence-only charge inference.
2. The 0.11% of molecules whose charges that step got wrong were found by comparing against
   the template repair, then dropped and recomputed with the template repair.

The tars on Zenodo were split by hand; 180 splits by size, so its tar boundaries can differ,
but the HDF5 files inside are the same.

Running this workflow as written gives the template-repaired result in one pass. Because the
test set was sampled before the repair (and then repaired in place), a fresh run of 120 can
pick different test IDs than the released test set.
