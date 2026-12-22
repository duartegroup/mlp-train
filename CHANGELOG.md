# Changelog

All notable user-facing changes to mlp-train are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Add new entries under `[Unreleased]`, with a link to the pull request.

## [Unreleased]

### Added

- NPT molecular dynamics with ASE, using the `pressure` and `compress` arguments of `run_mlp_md` ([#105], [#120])
- `PlumedCNCV`, a coordination number collective variable ([#114], [#141])
- `ConfigurationSet.load_xyz` can load energies, forces and the box from extended xyz files ([#117])
- `keep_al_trajs` option to save the active learning trajectories ([#125])
- `SoapDescriptor`, with an optional `centers` argument to choose the atoms used as SOAP centres ([#131], [#134], [#262])
- `Configuration.solvate` to solvate a configuration in a named or custom solvent ([#137], [#151])
- Documentation website ([#128])
- QM output files are kept in `QM_outputs`; disable with `keep_output_files=False` ([#147])
- `n_cores_pp` argument of `ConfigurationSet.single_point` to set the number of cores per calculation ([#150])
- Fine-tuning of MACE foundation models ([#159]), including multi-head fine-tuning with `Config.mace_params['pt_train']` ([#180])
- cuequivariance acceleration for MACE, enabled with `Config.mace_params['cueq']` ([#175])
- `Config.mace_params['valid_file']` to train MACE against a specific validation set ([#199])
- `Configuration.from_orca_file` and `ConfigurationSet.from_orca_files` to load ORCA outputs ([#181])
- Histograms of energy and force errors, including by element and by atom index ([#182], [#234])
- Pixi environments for installing the MACE backend ([#239])
- Time limits for active learning, so that a stuck worker no longer blocks the run: `Config.process_timeout` for each worker (8 hours by default) and `Config.dynamics_timeout` for each ASE trajectory (off by default) ([#240], [#287])
- `al_starting_configs` argument of active learning, to start each trajectory from a different configuration ([#244])
- `allow_duplicates` argument of `ConfigurationSet.from_xyz` ([#255])
- `friction` and `seed` arguments of `run_mlp_md` for Langevin dynamics ([#283])

### Changed

- **Breaking:** Python 3.12 or newer is required ([#254], [#265])
- **Breaking:** `AtomicEnvSimilarity` and `AtomicEnvDistance` require a `descriptor` argument, such as a `SoapDescriptor` ([#138], [#140])
- **Breaking:** adding two `ConfigurationSet`s returns a new set instead of modifying the left-hand one ([#252])
- **Breaking:** `ConfigurationSet.extend`, `+` and `+=` skip duplicates, as `append` does, and `append` raises `TypeError` for anything that is not a `Configuration`, including `None` ([#246])
- **Breaking:** `ConfigurationSet.compare` raises an error if its `.npz` file already exists, instead of loading it ([#256])
- `ConfigurationSet.load_xyz` raises an error if `load_forces=True` and the file has no forces ([#272])
- MACE stochastic weight averaging (`swa`) is off by default ([#179])
- MACE `num_workers` defaults to 8, or the number of CPUs if lower ([#226])
- ASE updated to 3.28 ([#258])
- `import mlptrain` is faster, as heavy dependencies are only imported when needed ([#215])

### Removed

- **Breaking:** the GAP and NequIP potentials ([#230])
- **Breaking:** the `mlptrain.descriptors` module, replaced by `SoapDescriptor` ([#138])

### Fixed

- Error table after MACE training ([#104])
- Extra time is no longer added in the first active learning iteration with a PLUMED bias ([#142])
- CUDA initialisation errors when running metadynamics in parallel ([#161])
- MACE checkpoints are removed after training, so a later active learning iteration cannot load an outdated model ([#185])
- Repeated log messages when using MACE ([#214], [#241])
- Random rotations of solvent molecules are now uniformly distributed ([#277], [#280])
- Active learning no longer stops with an error when no trajectory selects a structure ([#287])
- `MAD` loss could not be used, and `RMSE` failed to compute its error bar ([#290])
- Gaussian fitting in umbrella sampling raised an error ([#290])
- `max_e_threshold` in active learning now works when some reference calculations fail ([#290])

## [1.0.0b0] - 2024-05-30

First pre-release, corresponding to the paper
[Modeling Chemical Processes in Explicit Solvents with Machine Learning Potentials](https://doi.org/10.26434/chemrxiv-2023-ktscq).

[Unreleased]: https://github.com/duartegroup/mlp-train/compare/v1.0.0b0...HEAD
[1.0.0b0]: https://github.com/duartegroup/mlp-train/releases/tag/v1.0.0b0
[#104
105
114
117
120
125
128
131
134
137
138
140
141
142
147
150
151
159
161
175
179
180
181
182
185
199
214
215
226
230
234
239
240
241
244
246
252
254
255
256
258
262
265
272
277
280
283
287
290]: https://github.com/duartegroup/mlp-train/pull/104
105
114
117
120
125
128
131
134
137
138
140
141
142
147
150
151
159
161
175
179
180
181
182
185
199
214
215
226
230
234
239
240
241
244
246
252
254
255
256
258
262
265
272
277
280
283
287
290
