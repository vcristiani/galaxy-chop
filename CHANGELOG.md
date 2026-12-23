# GalaxyChop Changelog


<!-- BODY -->

## Version 1.0rc3 (2026-12-23)

First release candidate of 1.0. Please report any problem in the
[issue tracker](https://github.com/vcristiani/galaxy-chop/issues): the final
1.0 will follow once the candidate is validated.

Note: `1.0rc1` and `1.0rc2` were never published to PyPI, because the
automated upload failed to authenticate. `1.0rc3` has the same library
code as `1.0rc1`; only the version number, the README and the publishing
workflow changed.

- Every implemented method is a-priori stable; for future changes, a deprecation strategy will be implemented.

- Multiple utilities to transform the galaxy in multiple formats:

    - `Galaxy.to_dict()`: This method converts the Galaxy object into a Python dictionary. It extracts all the relevant attributes and their values from the Galaxy object and organizes them into a dictionary format and by coercing all the attributes units.
    - `Galaxy.disassemble()`: Used to break down a complex Galaxy object into its individual components or sub-elements in a signle plain dictionary. The output of this method can be used to create a new galaxy with the `galaxychop.mkgalaxy()` function.
    - `Galaxy.to_dataframe()`: Responsible for converting a Galaxy object into a pandas DataFrame. This is particularly useful when you want to perform data analysis or manipulation using the powerful features of pandas.
    - `Galaxy.to_hdf5()`: This method is used to save the Galaxy data in the [HDF5 (Hierarchical Data Format version 5)](https://en.wikipedia.org/wiki/Hierarchical_Data_Format) file format. HDF5 is a versatile and efficient file format for storing large and complex datasets. This method allows you to serialize the Galaxy object and store it in an HDF5 file, making it accessible for later retrieval and analysis.

- The utility previously implemented in the jcirc function has now become a method
  within the `Galaxy` class called `Galaxy.stellar_dynamics()`.

- New projected (IFU-like) maps: `Galaxy.projected_maps()` (shortcut to
  `galaxychop.core.maps.projected_maps()`) projects the galaxy edge-on or
  face-on onto a square grid centered on the origin, and returns one row per
  pixel with its particle count, mass, surface density and mass weighted
  line of sight velocity and dispersion. `Galaxy.plot.projected_map()` draws
  any of them. `DecomposedGalaxy.projected_maps()` and its plot also take
  `components`, to map only some components on the grid of the whole galaxy.
  See the new "Projected maps" tutorial.

- New `TemplateTransfer`: decomposes galaxies with any scikit-learn
  classifier, either already trained or trained (on a copy) with the stars
  of reference `DecomposedGalaxy` objects, labeled with their component:
  `TemplateTransfer(RandomForestClassifier()).fit([gal0, gal1])`.
  The decomposition is probabilistic when the classifier has
  `predict_proba()`. The training stars are weighted by their mass
  (`mass_weighted=True`, as `total_mass()` reports the components), unless
  the classifier does not accept `sample_weight`, which emits a warning.
  The training galaxies must share their component names (`ValueError`
  otherwise), and mixing labels of different methods emits a warning. The
  training is always explicit: unless the given classifier is already
  trained, `fit(galaxies)` (which returns the same instance) must be called
  before `decompose()`, which otherwise raises `NotFittedError`. Only the
  trained classifier is kept, not the training galaxies, so a trained
  `TemplateTransfer` can be pickled, trained once and used in parallel.

- **Behavior change:** every alignment entry point now uses the same default
  radius, `r_cut=30` kpc (`galaxychop.preproc.DEFAULT_R_CUT`): only the
  stars inside it define the rotation, so the alignment follows the disk
  and not the stellar halo or satellites. Before, `Aligner()` used 30 kpc
  but `star_align()`, `is_star_aligned()`, `center_and_align()`,
  `is_centered_and_aligned()` and `gchop decompose` used every star, so
  the same galaxy could end up with different orientations. Pass
  `r_cut=None` (`--r-cut inf` in the CLI) to use every star as before.
  Also, `Aligner.checker()` now checks with the aligner's own `r_cut`, and
  aligning with no stars inside `r_cut` raises a `ValueError` instead of
  silently producing `NaN` coordinates.

- Documentation: new "HDF5 file format" page in the User Guide, with the
  full specification of the version 2.0 files written by `to_hdf5()`
  (layout, columns and units, attributes and HDF5 types) and examples of
  how to read them without GalaxyChop in Python, R, Julia, C, C++ and
  Fortran. The API reference now documents `DecomposedGalaxy` and links to
  the documentation of Python, NumPy, pandas, Matplotlib, Astropy and h5py.

- The decomposition models live in the `galaxychop.decomposers` package
  (formerly `galaxychop.models`).

- Now the decomposition models are stateless and return a `DecomposedGalaxy`
  object (formed by `DecomposedParticleSet` instances): the same galaxy, where
  every particle also has its component (`components`) and label (`labels`).
  It can calculate the number of particles and the deterministic and
  probabilistic mass fractions of each component via
  `DecomposedGalaxy.total_mass()`, and its plots (`DecomposedGalaxy.plot`)
  group the particles by component. Components without a physical name
  (e.g. KMeans clusters) are labeled with their number.

- Decompositions now track whether they are deterministic (hard assignment,
  e.g. KMeans) or probabilistic (soft/fuzzy assignment, e.g. GaussianMixture)
  through the `has_probabilities` flag, consistently propagated across
  `DecomposedParticleSet`, `DecomposedGalaxy` and HDF5 persistence. For
  probabilistic decompositions, `total_mass()` additionally reports the
  expected ("probabilistic") mass and mass fraction per component, weighting
  each particle's mass by its membership probability.

- `Galaxy.to_hdf5()` / `galaxychop.read_hdf5()` now also support
  `DecomposedGalaxy` objects, persisting the decomposition method, the
  component/label assignment and, when present, the membership
  probabilities. Reading older HDF5 files (format versions 1.0 and 2.0)
  remains supported for backwards compatibility.

- Fixed a bug in the common decomposition pipeline
  (`GalaxyDecomposerABC.decompose()`) that could silently assign particles
  to the wrong component: the per-particle component array was sorted by
  value before being written back into the full particle array, which only
  produced correct results when a decomposer happened to return its labels
  already in ascending order. This affected every decomposer that goes
  through `decompose()` (JThreshold, JHistogram, KMeans, GaussianMixture,
  AutoGaussianMixture, JEHistogram).

- Fixed the matrix every decomposer receives in `split()`: it also included
  the particle type as one more attribute. `JHistogram` histogrammed it
  together with the circularity, leaving almost no stars in the spheroid,
  and `AutoGaussianMixture` fitted its gaussians on that extra constant
  column (its results change).

- Fixed `ParticleSet.total_mass()`, which returned the mass in squared solar
  masses, and saving a `DecomposedGalaxy` to HDF5.

- Fixed `Galaxy.stellar_dynamics()` failing with `ValueError: setting an array
  element with a sequence` on galaxies with few particles, when an energy bin
  held a single one (recent NumPy versions no longer convert a length-1 array
  to a scalar implicitly).

- Fixed the sign of the potential computed with the `grispy` backend: it
  was positive, now it is negative like the `numpy` and `numba` ones.

- Galaxies without potential stay without it: `Galaxy.disassemble()`
  returns `None` (instead of NaN arrays) in `potential_*`, so the
  preprocessors and `mkgalaxy(**galaxy.disassemble())` no longer report
  `has_potential_=True`; and they can be read back from HDF5.

- `preproc.is_star_cutted()` (and `Cutter.checker()`) now checks that no
  star lies beyond `num_radii` half-mass radii (within `rtol`/`atol`); it
  always returned `True`. Cropping is not idempotent (the half-mass radius
  shrinks), so a freshly cropped galaxy may return `False`.

- `scipy` is no longer a direct dependency.

- All parameters with defaults, now are keyword only.

- Plots support a `lmap` parameter (label-map) which allows to arbitrarily
  rename particle types and components. In addition, the models that "know"
  which component is which name them through
  `get_component_name_mapping()`.

- New plotting API: `hist`, `hist2d`, `kde`, `kde2d` and `rotation_curve`
  for the galaxy, and `sdyn_hist`, `sdyn_hist2d`, `sdyn_kde` and
  `sdyn_kde2d` for the stellar dynamics. Every particle type and component
  has a fixed look, configurable in `galaxychop.config`. The scatter and
  pairplot plots and the `labels` parameter were removed.

- Circular velocities from the enclosed mass, measured from the origin:
  `Galaxy.galaxy_circular_velocity_` (whole galaxy),
  `ParticleSet.ptype_circular_velocity_` (each particle type on its own),
  `DecomposedParticleSet.component_circular_velocity_` (each component on its
  own), and the underlying `galaxychop.utils.cvelocity.circular_velocity()`.
  `ParticleSet.radius_` gives the distance of each particle to the origin.
  `rotation_curve()` warns if the galaxy is not centered.

- New `gchop` command line interface: `gchop methods`, `gchop info`,
  `gchop plot` and `gchop decompose`.

- Rich HTML representations of galaxies and particle sets for Jupyter.

- Python 3.11 to 3.15 are supported.

- All preprocessing utilities now live in the `preproc` package.

  It was also unified the idea that it is a 'preprocessor,' something that takes in a galaxy and returns a transformed galaxy. Additionally, we accept some functions in this package that serve to evaluate the transformations.

- The `utils` package now only has modules useful for GalaxyChop development.

- Migrated the entire galaxy architecture to a `ParticleSet` that abstracts
  over the concept of Gas, DM and Stars independently but with the same code.

- The quality has been tightened.

- Installation: the README and the documentation explain that `h5py` may have
  to be compiled from source on the newest Python versions (it needs a C
  compiler, the HDF5 development files and the Python headers).

- The repository now has an `AGENTS.md` (and a `CLAUDE.md` that imports it)
  describing the code layout, commands and conventions for coding agents.


## Version 0.2

- First public release