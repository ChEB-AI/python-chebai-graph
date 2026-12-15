# Self-supervised pretraining

python-chebai-graph supports two ways of pretraining a GNN encoder on unlabeled molecules
before it is fine-tuned on a labeled dataset (e.g. ChEBI50 or a MoleculeNet task):

| approach | model | data | loss |
|----------|-------|------|------|
| multi-task masking (this document) | `GATGraphPretraining` | PubChem, cached or streamed (flat or augmented graphs) | sum of pretext-task losses, computed by the model |
| masked-subgraph prediction (MSP, HiMol) | `GATMSPretraining` | ZINC15, augmented graphs | `chebai_graph.loss.msp.MSPPretrainingLoss` |

In both cases only the encoder (`gnn.*`) is transferred: the fine-tuning model loads it via
`pretrained_checkpoint` (see [Fine-tuning](#fine-tuning)). The MSP setup is described in the
README ("ZINC15 pretraining"), with model config `configs/model/pretraining/gat_msp.yml` and
data config `configs/data/augmented/pretraining/zinc15.yml`.

## Multi-task masking pretraining

`chebai_graph.models.GATGraphPretraining` masks every batch, embeds the masked graph with a
GATv2 encoder and lets a set of pretext tasks predict what was hidden. The loss is the
(weighted) sum of the task losses. With `tasks: [atom_type]` this is AttrMask
(Hu et al., 2020); with tasks on several levels it is hierarchical multi-task pretraining in
the spirit of Hi-Mol (Zang et al., 2023).

### Tasks

| level    | task             | input                                | loss          |
|----------|------------------|--------------------------------------|---------------|
| atom     | `atom_type`      | masked atom                          | cross-entropy |
| atom     | `atom_num_hs`    | masked atom                          | cross-entropy |
| atom     | `bond_type`      | removed bond (atom pair)             | cross-entropy |
| atom     | `bond_link`      | removed bond vs. unbonded atom pair  | binary CE     |
| FG       | `fg_type`        | masked FG node (augmented graphs)    | cross-entropy |
| molecule | `atom_count`     | graph readout                        | smooth L1     |
| molecule | `bond_count`     | graph readout                        | smooth L1     |
| molecule | `hydrogen_count` | graph readout                        | smooth L1     |
| molecule | `mol_weight`     | graph readout                        | smooth L1     |
| molecule | `total_charge`   | graph readout                        | smooth L1     |

The graph readout is the embedding of the graph node on augmented graphs and the sum over
all nodes on flat graphs. Counts and the molecular weight are regressed as `log(1 + value)`.
Targets outside the shared token vocabulary (e.g. an unusual number of hydrogens) are
encoded as `-1` and ignored.

Common task combinations (set `--model.init_args.tasks=[...]`):

| strategy   | tasks |
|------------|-------|
| `attrmask` | `atom_type` |
| `atom`     | `atom_type, atom_num_hs, bond_type, bond_link` |
| `fg`       | `fg_type` (augmented graphs only) |
| `molecule` | `atom_count, bond_count, hydrogen_count, mol_weight` |
| `global`   | `fg` + `molecule` (no `fg_type` on flat graphs) |
| `all`      | `atom` + `global` (default of the configs) |

`total_charge` is available but not part of the defaults, since almost all PubChem molecules
are neutral.

### Masking

`chebai_graph/models/pretraining/masking.py` draws new masks for every batch; only the masks
that the selected tasks need are drawn.

- `mask_rate` (default 0.15) of the atoms, bonds and FG nodes are masked. A masked node
  keeps only its first `n_shared_node_columns` features: on augmented graphs these are the
  three node-type columns of `AtomNodeLevel` (`n_shared_node_columns: 3`); on flat graphs
  nothing stays visible (`0`).
- Masked bonds are removed in both directions. For each removed bond, an unbonded atom pair
  of the same molecule is drawn as a negative example for `bond_link`.
- `hide_graph_node_features: true` zeroes the RDKit descriptors of the graph node, since
  they contain the molecule-level targets.
- Validation and test batches use fixed masks (seeded per batch), so their losses are
  comparable over time.
- `task_weighting: learned` replaces the plain sum by softmax-weighted task losses
  (as in Hi-Mol).

Masking assumes that the atom nodes of each graph come before its FG and graph nodes, as
produced by all graph readers of this package.

## PubChem datasets

All PubChem datasets download a fixed monthly PubChem release (`pubchem_release`, the
folder name on the PubChem FTP server, default `2026-09-01`) and yield RDKit molecules,
so they are processed by the same graph readers as ChEBI.

| graph layout | cached | streamed | matching fine-tuning dataset |
|--------------|--------|----------|------------------------------|
| flat (atoms and bonds) | `PubChemFlatPretraining` | `PubChemFlatStream` | `ChEBI50GraphProperties` |
| augmented, GNWA_FGWA_WFGE | `PubChem_GNWA_FGWA_WFGE_AugmentedPretraining` | `PubChem_GNWA_FGWA_WFGE_AugmentedStream` | `ChEBI50_GNWA_FGWA_WFGE_AsPerNodeType` |
| augmented, WFGE_WGN | `PubChemAugmentedPretraining` | `PubChemAugmentedStream` | `ChEBI50_WFGE_WGN_AsPerNodeType` |

The pretraining datasets add the targets of the pretext tasks to every graph
(`PretrainingTargetsMixIn`: `y_atom_type`, `y_atom_num_hs`, `y_bond_type`, `y_fg_type` and
the per-graph `y_num_atoms`, `y_num_bonds`, `y_num_hydrogens`, `y_mol_weight`,
`y_total_charge`). The targets are read from the encoded properties, independent of the
column layout of the node features. `PubChemGraphProperties` gives flat PubChem graphs
without targets.

**Vocabulary.** Like all graph datasets, the PubChem datasets use the shared token files in
`chebai_graph/preprocessing/bin/_shared`. Their encoders are *frozen*
(`IndexEncoder.frozen`): PubChem never adds tokens to these files, and tokens that do not
occur in them are encoded as unknown (all-zero rows). This keeps the feature layout of the
pretraining data equal to that of the fine-tuning data.

### Cached datasets

The cached datasets process a random subset of the release once and keep all graphs in
memory, which works for up to a few hundred thousand molecules. `n_samples` sets the
subset size (`0` = the whole release) and `sample_seed` the seed for drawing it.

### Streamed datasets

The streamed datasets build the graphs in the dataloader workers while training, so
pretraining can use the whole release (more than 120 million molecules):

- The molecules are read in a fixed random order (a permutation of the release seeded with
  `stream_seed`), each molecule once in a single epoch. A shorter run therefore sees a
  prefix of the molecules of a longer one.
- The first `validation_size` molecules of the permutation are held out for validation and
  kept in memory. `stream_size` limits the number of training molecules (`null` = all).
- `max_atoms` skips molecules with more heavy atoms.
- `zero_graph_node_descriptors: true` uses zeros instead of the RDKit descriptors of the
  graph node. This is only valid together with `hide_graph_node_features: true`, but it
  saves most of the featurization time.
- `prepare_data` downloads the release once, indexes its lines and draws the permutation;
  these files are stored under `data/Pubchem/<release>/stream/`.

The streamed datasets produce the same graphs and targets as the cached ones
(see `tests/integration/testPubChemStream.py`).

## Running

The commands follow the README convention and are run from the `python-chebai` checkout.

Pretraining on the augmented graph (GNWA_FGWA_WFGE layout):

```bash
python -m chebai fit \
  --trainer=../python-chebai-graph/configs/training/pretrain_trainer.yml \
  --model=../python-chebai-graph/configs/model/pretraining/gat_multitask_augmented.yml \
  --data=../python-chebai-graph/configs/data/pretraining/pubchem_stream_augmented.yml \
  --data.init_args.batch_size=128 --data.init_args.num_workers=8 \
  --data.init_args.persistent_workers=false
```

For the flat graph, use `gat_multitask_flat.yml` and `pubchem_stream_flat.yml`. Useful
overrides: `--model.init_args.tasks=[atom_type]`,
`--data.init_args.stream_size=1000000`, `--data.init_args.validation_size=10000`.

`configs/training/pretrain_trainer.yml` runs one pass over the stream, validates every
2000 steps and writes these checkpoints:

- `latest.ckpt` every 500 steps. Resume an interrupted run with
  `--ckpt_path=<run>/checkpoints/latest.ckpt`; the stream continues where it stopped.
- `molecules_<n>.ckpt` after 1, 10 and 100 million training molecules
  (`MoleculeMilestoneCheckpoint`), e.g. for data-scaling comparisons from a single run.
- `final.ckpt` when pretraining ends: the encoder to fine-tune.
- `best_*.ckpt` / `last.ckpt` by validation loss.

For orientation: one pass over the full release took 19 to 58 hours on a single A100 or
H100 GPU, depending on the graph layout and the tasks.

## Fine-tuning

Every model based on `GraphNetWrapper` (e.g. `GATGraphPred`, `GATAMGPoolGraphPred`) accepts
`pretrained_checkpoint`. It loads the encoder weights (`gnn.*`) of a pretraining checkpoint;
pooling and the classification head start from scratch.

```bash
python -m chebai fit --trainer=configs/training/default_trainer.yml \
  --model=../python-chebai-graph/configs/model/augmented/pooling/amg_pool/gat.yml \
  --model.init_args.pretrained_checkpoint=<pretraining run>/checkpoints/final.ckpt \
  --data=../python-chebai-graph/configs/data/augmented/final/chebi50_final_augmented.yml \
  ...
```

The encoder `config` and the node and edge features must match exactly between
pretraining and fine-tuning; loading fails otherwise. The shipped configs are paired as
follows (checked by `tests/unit/configs/testPretrainingConfigs.py`):

| pretraining data / model | fine-tuning data / model |
|--------------------------|--------------------------|
| `data/pretraining/pubchem_stream_flat.yml` / `model/pretraining/gat_multitask_flat.yml` | `data/chebi50_graph_properties.yml` / `model/baselines/gat.yml` |
| `data/pretraining/pubchem_stream_augmented.yml` / `model/pretraining/gat_multitask_augmented.yml` | `data/augmented/final/chebi50_final_augmented.yml` / `model/augmented/pooling/amg_pool/gat.yml` |

To fine-tune with another dataset whose properties differ from those of the pretraining
data (e.g. ChEBI25), keep the same property list so that the feature dimensions stay equal.

## Memory

Processing the property caches of large datasets is done in chunks of
`DataPropertiesSetter.PROPERTY_CHUNK_SIZE` molecules (default 10,000). Loaded properties
stay compressed until they are merged into their graph, and the processed data loaded
during `setup` is reused for the splits instead of being read twice.

## Tests

```bash
python -m unittest discover -s tests/unit -t . -p "test*.py"
python -m unittest tests.integration.testPubChemPretraining tests.integration.testPubChemStream
```

The integration tests process a few dozen molecules in temporary directories and need no
download.

## Credits

The multi-task pretraining, the PubChem datasets and streaming, and the memory
optimizations come from the bachelor thesis *Self-Supervised PubChem Pretraining of GATv2
on Hierarchical Molecular Graphs for ChEBI Classification* (Kurt Steinkamp, Osnabrück
University, 2026). The experiments, launch scripts and analyses of the thesis are in
[KurtSt/Bachelor_thesis_pretraining_for_GNNs](https://github.com/KurtSt/Bachelor_thesis_pretraining_for_GNNs).

References:

- Hu, W. et al. Strategies for Pre-training Graph Neural Networks. ICLR 2020.
- Zang, X., Zhao, X. & Tang, B. Hierarchical Molecular Graph Self-Supervised Learning for
  property prediction. Commun Chem 6, 34 (2023).
