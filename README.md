# MCRpy

<p align="center"><img src="images/MCRpy-logo_png.png" height="150" alt="MCRpy logo"> </img></p>

## Microstructure Characterization and Reconstruction in Python

Microstructure characterization and reconstruction (MCR) is an emerging field of computational materials engineering that allows to

1. create a plausible 3D volume element from a 2D slice like a microscopy image for numerical computations,
2. create a set of similar microstructures given one realization, and
3. create smooth transitions between given microstructures by interpolating and sampling in the descriptor space.

MCRpy provides a simple way to characterize a microstructure with a set of descriptors and to reconstruct new microstructures **given these descriptors**. A microstructure can consist of phases or, like an EBSD map, of crystallographic orientations.

A key feature of MCRpy is its modularity and extensibility: You can combine **any** descriptors in **any** loss function and use **any** optimizer to solve the emerging optimization problem.

<p align="center"><img src="images/schema.png" height="200" alt="MCRpy schema"> </img></p>

**Contents**:\
[1) Installation](#installation)\
[2) Dependencies](#dependencies)\
[3) Getting started](#getting-started)\
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[a) Command line interface](#command-line-interface)\
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[b) Python package](#python-package)\
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[c) Graphical user interface](#graphical-user-interface)\
[4) Quick start](#quick-start)\
[5) Viewing results](#viewing-results)\
[6) Examples](#examples)\
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[a) From 2D to 3D](#from-2d-to-3d)\
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[b) Single-phase vs multi-phase](#single-phase-vs-multi-phase)\
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[c) Descriptors](#descriptors)\
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[d) Descriptor weights](#descriptor-weights)\
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[e) Multigrid](#multigrid)\
[7) Orientation microstructures](#orientation-microstructures)\
[8) Descriptors, optimizers and losses](#descriptors-optimizers-and-losses)\
[9) Extending MCRpy by plugins](#extending-mcrpy-by-plugins)\
[10) Related projects](#related-projects)\
[11) Information](#information)\
[12) License](#license)

## Installation

### Editable install

Extensibility is a central advantage of MCRpy. If you want to define your own descriptors and use them for reconstruction, you need an editable install (note the dot at the end).
This also downloads the example microstructures used below, so we recommend it in any case.

```bash
git clone https://github.com/NEFM-TUDresden/MCRpy.git
cd MCRpy
pip install -e .
```

For the graphical user interface, use `pip install -e ".[GUI]"` instead.

### Simple install

```bash
pip install mcrpy
```

This installs the release 0.2.0 from 2024. It does not contain the orientation features and does not allow to edit the code and add plugins.

### For HPC

On HPC clusters, it can be challenging to pip-install a Python package and at the same time keep access to pre-compiled modules like tensorflow. If the tensorflow installation has not been compiled for the correct hardware, the MCRpy performance can be quite underwhelming. A simple solution is to

1. copy the MCRpy source code into the desired workspace
2. load the modules that satisfy the dependencies
3. add MCRpy to the `$PYTHONPATH`

## Dependencies

MCRpy was last tested with Python 3.12 and the following packages:

| package        | tested version | remark                                                                         |
| -------------- | -------------- | ------------------------------------------------------------------------------ |
| NumPy          | 2.5.2          |                                                                                |
| TensorFlow     | 2.21.0         |                                                                                |
| SciPy          | 1.18.1         | at least 1.12, for `LBFGSGPU`                                                  |
| Matplotlib     | 3.11.1         |                                                                                |
| pyevtk         | 1.7.0          | export to paraview                                                             |
| imageio-ffmpeg | 0.6.0          | optional, for animations                                                       |
| Gooey          | not tested     | optional, for the graphical user interface                                     |

Apart from SciPy, the minimum versions in `setup.py` are those of the first release.
For 3D visualization, you might want to install [paraview](https://www.paraview.org/).

A GPU is technically not needed, but helps a lot and is practically indispensable in 3D.
The code should in principle be platform-independent, but we are testing mainly on Linux.

## Getting started

MCRpy can be used

1. as a command line tool, intended for automated and large-scale application and for high-performance computers without GUI,
2. as a PIP-installable Python library, intended for performing advanced and custom operations in the descriptor space, and
3. as a regular program with graphical user interface (GUI), intended for non-programmers and as an easy introduction to MCR.

**WARNING**: MCRpy is intended as a flexible research platform, not as a stable production software. Not all parameter configurations lead to the expected results. As a starting point for choosing parameters, see the [examples](#examples)!

### Command line interface

The most efficient way to use MCRpy is probably by the command line interface, allowing for automation and HPC application. There is one command for each action:

| command                | action                                                                                                  |
| ---------------------- | ------------------------------------------------------------------------------------------------------- |
| `mcrpy_characterize` | compute the descriptors of one or more microstructures                                                  |
| `mcrpy_reconstruct`  | reconstruct a microstructure from descriptors                                                           |
| `mcrpy_match`        | characterize a microstructure and reconstruct it right away                                             |
| `mcrpy_merge`        | merge the descriptors of several 2D slices, for example of orthogonal sections, for a 3D reconstruction |
| `mcrpy_smooth`       | smooth a microstructure                                                                                 |
| `mcrpy_view`         | view microstructures, descriptors and convergence data, see [Viewing results](#viewing-results)          |

`--help` lists all options of a command. For example, this reconstructs a volume of `64x64x64` voxels from a 2D slice:

```bash
mcrpy_match --microstructure_filenames example_microstructures/pymks_ms_64x64_1.npy \
         --descriptor_types Correlations Variation --descriptor_weights 1 10 \
         --add_dimension 64 --limit_to 8
```

You can automate this in loops very simply to reconstruct multiple microstructures. The index `i` is passed to the `--information` argument to have it added to all filenames, so the files don't override each other.

```bash
mcrpy_characterize --microstructure_filenames example_microstructures/pymks_ms_64x64_1.npy --limit_to 8 --descriptor_types Correlations Variation
for i in {1..9} 
do
    mcrpy_reconstruct --descriptor_filename results/pymks_ms_64x64_1_characterization.pickle \
        --extent_x 64 --extent_y 64 --extent_z 64 --limit_to 8 --information ${i} \
        --descriptor_types Correlations Variation --descriptor_weights 1 10
done
```

### Python package

You can import MCRpy as a regular Python package to obtain direct access to the underlying objects. In this example, we characterize two microstructure slices, interpolate between them in the descriptor space and reconstruct the interpolated values.

```python
import mcrpy

# define settings
limit_to = 8
descriptor_types = ['Correlations', 'Variation']
characterization_settings = mcrpy.CharacterizationSettings(descriptor_types=descriptor_types, 
    limit_to=limit_to)
reconstruction_settings = mcrpy.ReconstructionSettings(descriptor_types=descriptor_types, 
    limit_to=limit_to, use_multigrid_reconstruction=True)

# load microstructures
ms_from = mcrpy.load('example_microstructures/pymks_ms_64x64_1.npy')
ms_to = mcrpy.load('example_microstructures/pymks_ms_64x64_3.npy')

# characterize microstructures
descriptor_isotropic = mcrpy.characterize(ms_from, characterization_settings)
descriptor_elongated = mcrpy.characterize(ms_to, characterization_settings)

# merge descriptors
descriptor_from = mcrpy.merge([descriptor_isotropic])
descriptor_to = mcrpy.merge([descriptor_elongated, descriptor_isotropic])

# interpolate in descriptor space
d_inter = mcrpy.interpolate(descriptor_from, descriptor_to, 5)

# reconstruct from interpolated descriptors and save results
for i, interpolated_descriptor in enumerate(d_inter):
    convergence_data, ms = mcrpy.reconstruct(interpolated_descriptor, (128, 128, 128), 
        settings=reconstruction_settings)
    mcrpy.view(convergence_data)
    smoothed_ms = mcrpy.smooth(ms)
    smoothed_ms.save(f'ms_interpolated_{i}.npy')
```

### Graphical user interface

Thanks to the great package [Gooey](https://github.com/chriskiehl/Gooey), MCRpy can also be used through a simple GUI. Install it as described in [Installation](#installation) and start it with `mcrpy`.
The actions on the left are the commands above, and the settings in the center have the same names as the command line options.
For orientation microstructures, use the command line or Python, because the GUI has no option `--ori_repr` yet.

<p align="center"><img src="images/mcrpy_gui.png" height="400" alt="MCRpy GUI"> </img></p>

## Quick start

Simple 2D match using two-point correlations only.

```bash
mcrpy_match --microstructure_filenames example_microstructures/pymks_ms_64x64_2.npy \
                --limit_to 16 --descriptor_types FFTCorrelations
```

Or reducing `limit_to` from its default `16` to `8` and using multigrid reconstruction.

```bash
mcrpy_match --microstructure_filenames example_microstructures/pymks_ms_64x64_2.npy \
                --limit_to 8 --descriptor_types FFTCorrelations \
                --use_multigrid_reconstruction
```

You can also just characterize the microstructure without reconstructing it:

```bash
mcrpy_characterize --microstructure_filenames example_microstructures/pymks_ms_64x64_2.npy \
       --limit_to 16 --descriptor_types Correlations Variation
```

And then reconstruct later:

```bash
mcrpy_reconstruct --descriptor_filename results/pymks_ms_64x64_2_characterization.pickle \
                        --descriptor_types Correlations Variation \
                        --extent_x 64 --extent_y 64 \
                        --limit_to 16 --use_multigrid_reconstruction
```

## Viewing results

By default, the results are written to the folder `results`. The file names start with the name of the original microstructure:

| file                                         | content                                                         |
| -------------------------------------------- | --------------------------------------------------------------- |
| `pymks_ms_64x64_2.npy`                     | copy of the original microstructure                             |
| `pymks_ms_64x64_2_characterization.pickle` | its descriptors                                                 |
| `pymks_ms_64x64_2_reconstructed.npy`       | the reconstructed microstructure                                |
| `pymks_ms_64x64_2_convergence_data.pickle` | loss and intermediate microstructures during the reconstruction |

`mcrpy_view`, or the view action in the GUI, shows all of them:

```bash
mcrpy_view example_microstructures/pymks_ms_64x64_2.npy
mcrpy_view results/pymks_ms_64x64_2_characterization.pickle
mcrpy_view results/pymks_ms_64x64_2_reconstructed.npy
mcrpy_view results/pymks_ms_64x64_2_convergence_data.pickle
```

You can view the plots interactively or have them saved with the `--savefig` option.
These are the descriptors of the 3D example in the [command line interface](#command-line-interface):

<p align="center"><img src="images/mcrpy_descriptors.png" height="300" alt="Descriptor visualization"> </img></p>

You can see that multigrid descriptors with three layers were used and no multiphase.
For three-point correlations, only the subset of two-point correlations are plotted for clarity.
The variation is plotted by a bar plot (not shown here).

A 3D microstructure can not be displayed directly by MCRpy, but `--savefig` exports it to paraview:

```bash
mcrpy_view results/pymks_ms_64x64_1_reconstructed.npy --savefig
```

<p align="center"><img src="images/mcrpy_last_frame.png" height="400" alt="Example for viewing MS"> </img></p>

The convergence data is displayed interactively:

<p align="center"><img src="images/mcrpy_convergence.png" height="400" alt="MCRpy convergence"> </img></p>

In this window, you can

| key                   | action                                                                                                               |
| --------------------- | -------------------------------------------------------------------------------------------------------------------- |
| click on a blue dot   | display the corresponding microstructure                                                                             |
| `n` / `p`         | display the next / previous intermediate microstructure                                                              |
| `b` / `e`         | display the first / last one                                                                                         |
| `c`                 | cycle through phase indicator functions and the index of the largest indicator function at each position (max phase) |
| `r`                 | toggle between the raw and the decoded phase view                                                                    |
| `v` / `w`         | cycle forward / backward through the orientation views, such as inverse pole figure colors and grain boundaries      |
| `x` / `y` / `z` | 3D: choose the axis normal to the displayed slices                                                                   |
| mouse wheel           | 3D: scroll through the slices                                                                                        |
| `l`                 | change the y-axis to logarithmic                                                                                     |
| `?` button          | show these keys                                                                                                      |

and zoom and measure with your mouse as in any interactive `Matplotlib` plot.

## Examples

The example gallery uses MCRpy on the command line for brevity, but you can do the same in the GUI or in Python.

### From 2D to 3D

Here, you need to include the `Variation` and give it a higher weight, otherwise you will get noisy results.

```bash
mcrpy_match --microstructure_filenames example_microstructures/pymks_ms_64x64_1.npy \
                --limit_to 8 --descriptor_types Correlations Variation \
                --descriptor_weights 1 10 --add_dimension 64 \
                --use_multigrid_reconstruction
```

Do the same thing using also Gram matrices as descriptors. For Gram matrices, `limit_to` can not be as low as `8` because otherwise the internal average-pooling of the VGG-19 would have feature maps of shape 0 or less.

```bash
mcrpy_match --microstructure_filenames example_microstructures/pymks_ms_64x64_1.npy \
                --descriptor_types Correlations Variation GramMatrices \
                --descriptor_weights 1 2 200 --limit_to 16 \
                --add_dimension 64 --use_multigrid_reconstruction
```

If the GPU runs out of memory, lower `--slice_batch_pixels`, the number of pixels evaluated at once (default `16384`).

### Single-phase vs multi-phase

The multiphase setting is activated for the characterization by default, but deactivated for the reconstruction due to performance issues.
It can be deactivated for the characterization by `--no_multiphase` and activated for the reconstruction by `--use_multiphase`.
For structures with more than 2 phases, like the composite example given in the `example_microstructures`, it needs to be activated, otherwise you can switch it off.
Without multiphase, MCRpy will not use an indicator function for every phase, but only for phase `1`.
This is more memory-efficient but can sometimes be ill-conditioned.
For example, `alloy_resized_s.npy` has the grain boundaries marked as `0` and the rest as `1`, so if no multiphase is used, the reconstruction has to be carried out only based on the grains.
The following will fail:

```bash
mcrpy_match --microstructure_filenames example_microstructures/alloy_resized_s.npy \
                --descriptor_types Correlations
```

The second example, `alloy_inverted_s.npy` has phases `0` and `1` swapped and can be reconstructed easily:

```bash
mcrpy_match --microstructure_filenames example_microstructures/alloy_inverted_s.npy \
                --descriptor_types Correlations
```

So it would make sense to use multiphase to just describe both phases and be safe, right?

```bash
mcrpy_match --microstructure_filenames example_microstructures/alloy_resized_s.npy \
                --descriptor_types Correlations --use_multiphase
```

It turns out that this performs ok, but worse than single phase on the inverted structure for numerical reasons. For multiphase structures, the condition that the sum over all indicator functions should equal `1` at each pixel is only implemented by a penalty method currently, so it is not fulfilled exactly and high weights (`phase_sum_multiplier`) lead to numerical problems.

Generally, correlations as descriptors perform best for convex-shaped inclusions.
With other settings, the convergence might fail.
The Gram matrices are a more robust descriptor to include here.

### Descriptors

As shown in [this paper](https://www.sciencedirect.com/science/article/abs/pii/S1359645422000520) in Figure 8, there seems to be no single best descriptor for all microstructures, but the optimal choice depends on the microstructure. For example, correlations perform very well for most example microstructures, but not for the copolymer. In this case, Gram matrices are better.

```bash
mcrpy_match --microstructure_filenames example_microstructures/copolymer_resized_s.npy \
                --descriptor_types GramMatrices
```

<p align="center"><img src="images/mcrpy_copolymer.png" height="400" alt="Copolymer example"> </img></p>

All available descriptors are listed in [Descriptors, optimizers and losses](#descriptors-optimizers-and-losses).

### Descriptor weights

The `--descriptor_weights` set the importance of each descriptor in the loss function. The default is `1` for each descriptor.
MCRpy divides each weight by the norm of the desired descriptor, so that all descriptors start on a similar scale, whatever their size. For example, `--descriptor_types Correlations Variation --descriptor_weights 1 10` makes the relative error of the `Variation` count ten times as much as that of the `Correlations`.

**Note**: The weights are normalized since December 2026. Before, they multiplied the descriptors directly. To convert old weights, multiply each by the norm of its descriptor. For example, `1 100` for `Correlations Variation` with `--limit_to 8` corresponds to about `1 10` now.

In 3D, it is important that the `Variation` has a sufficiently high weight.
Also, it is important to know that descriptors are computed and prescribed on each slice separately.
For example, **in 2D**, if you do `--descriptor_types Correlations VolumeFractions --descriptor_weights 1 100`, i.e. weight the `VolumeFractions` 100 times higher than the `Correlations`, this does the same as `--descriptor_types Correlations --descriptor_weights 1`, since the information of the `VolumeFractions` is already included in the `Correlations`.
However, **in 3D** this changes a lot for gradient-based reconstruction, because it effectively penalizes variations of the `VolumeFractions` over slices. Every slice has to match the desired `VolumeFractions` **exactly**, whereas the `Correlations` matter little.
For gradient-based reconstruction, this usually means that every single pixel has the desired volume fraction and there is no structure. For the `SimulatedAnnealing` optimizer (Yeong-Torquato-Algorithm), it doesn't matter, since the `VolumeFractions` are fulfilled anyway.

### Multigrid

There are two settings, `use_multigrid_descriptor` and `use_multigrid_reconstruction`:

- `use_multigrid_descriptor` refers to a reduced descriptor accuracy for long-range information, similar to a feature pyramid, and is described in [this paper](https://www.sciencedirect.com/science/article/abs/pii/S0927025621001804). It applies to characterization and reconstruction and is switched on by default (`--no_multigrid_descriptor` switches it off).
- `use_multigrid_reconstruction` applies to reconstruction only and requires multigrid descriptors. Here, MCRpy first reconstructs downsampled versions of the structure (recursively). The coarsest level has at least `2 * limit_to` pixels per side. For example, for a `128x128` structure and `limit_to = 16`, MCRpy first reconstructs `32x32`, then `64x64` and finally `128x128`, always using the coarse solution as initialization. The advantage is that `max_iter` can be reduced. Also, it is especially important in 3D and for high-resolution structures to "get started".

The convergence curve below comes from the following command:

```bash
mcrpy_match --microstructure_filenames example_microstructures/alloy_inverted_s.npy \
                --descriptor_types Correlations \
                --use_multigrid_reconstruction
```

<p align="center"><img src="images/mcrpy_mg.png" height="400" alt="MCRpy convergence"> </img></p>

These options change the multigrid reconstruction:

- `--max_iter_per_level` sets `max_iter` for each level, from coarse to fine, for example `--max_iter_per_level 1000 500 200`.
- `--start_level` skips the coarser levels, for example to continue from an `--initial_microstructure_file`. Level `0` is the finest.
- `--minimal_resolution` replaces `limit_to` in the size of the coarsest level. Coarser levels of the descriptors are then not used.
- `--upsampling nearest` copies the pixels to the next level instead of interpolating linearly, so that no new phase values or orientations are created at the boundaries.
- `--stop_window` ends each level once the loss stagnates: once the best loss has improved by less than `--stop_rtol` (default `0.01`) of its value over the last `stop_window` evaluations.

## Orientation microstructures

Unlike typical Voronoi-based reconstruction frameworks, in MCRpy each pixel or voxel can hold a distinct crystallographic orientation. There is no explicit representation of grains. Instead, they should emerge in the process.

Different orientation representations (`Euler`, `Rodrigues`, `Quaternion`, `UnnormalizedQuaternion`, ...) and cubic, hexagonal and tetragonal symmetry are available. It is recommended to use unnormalized quaternions as a representation and orientation descriptors based on symmetrized hyperspherical harmonics (SHSH). For hexagonal and tetragonal symmetry, add `--n_shsh_terms 14` or `--n_shsh_terms 23`, so that the SHSH reach degree 8 like the default for cubic. The method is described in [Safi et al., Acta Materialia](#information).

### Reconstructing an EBSD map

The example is a part of an EBSD map of a cold-rolled and annealed Al-Mn alloy. This command characterizes the map and reconstructs a new map with the same statistics:

```bash
mcrpy_match --microstructure_filenames example_microstructures/ebsd_almn_128x128_Cubic_UnnormalizedQuaternion.npy \
                --ori_repr UnnormalizedQuaternion --symmetry cubic --limit_to 16 \
                --descriptor_types OrientationTwoPointCorrelations OrientationThreePointVariogram \
                    OrientationVariationMoments OrientationDisorientationDistribution \
                --optimizer_type LBFGSGPU --jit_compile --use_multigrid_reconstruction \
                --max_iter 2000 --seed 0
```

It takes about 5 minutes on an NVIDIA H100 GPU. On a CPU with 16 cores, expect about 40 minutes, and start with `--max_iter 200`.

<p align="center"><img src="images/mcrpy_orientation.png" height="300" alt="EBSD map and reconstruction"> </img></p>

To view the result, pass the orientation representation and the symmetry. The colors are those of the inverse pole figure along `z`.

```bash
mcrpy_view results/ebsd_almn_128x128_Cubic_UnnormalizedQuaternion_reconstructed.npy \
                --ori_repr UnnormalizedQuaternion --symmetry cubic
mcrpy_view results/ebsd_almn_128x128_Cubic_UnnormalizedQuaternion_convergence_data.pickle
```

In the convergence window, `v` and `w` cycle through the orientation views, such as inverse pole figure colors and grain boundaries, see [Viewing results](#viewing-results). For 3D results, add `--savefig` to the first command to export them to paraview.

### Using your own EBSD data

Save the map as a numpy array of shape `(rows, columns, 4)` with one quaternion per pixel:

- The scalar part comes first, and the quaternions rotate from the crystal to the sample frame. This is the convention of MTEX, so `a, b, c, d` can be exported directly.
- Clean the map and fill all pixels that are not indexed. MCRpy replaces `NaN` by `0`, which is not a valid orientation.
- The map is treated as periodic.
- In Python, load it with `mcrpy.Microstructure.from_npy(filename, ori_repr='UnnormalizedQuaternion', symmetry='cubic')`, because `mcrpy.load` assumes Rodrigues vectors.

### Orientation descriptors

The example uses these four descriptors, which complement each other. The symbols are those of the paper.

| descriptor                                | symbol | describes                                                          |
| ----------------------------------------- | ------ | ------------------------------------------------------------------ |
| `OrientationTwoPointCorrelations`       | S      | texture and spatial correlations of the orientations               |
| `OrientationThreePointVariogram`        | γ₃   | grain shape, from differences between three points                 |
| `OrientationVariationMoments`           | V_p    | sharp boundaries versus gradual changes between neighboring pixels |
| `OrientationDisorientationDistribution` | P      | disorientation angles between nearby pixels                        |

`OrientationVariationMoments` generalizes the phase descriptor `Variation`: a phase indicator only jumps between `0` and `1`, whereas the SHSH change by any amount between neighboring pixels, so that their higher moments tell boundaries from gradual changes.
Further descriptors are

- `ODFExpansion`: the texture only, as the mean of each SHSH,
- `OrientationTwoPointVariogram`: the two-point variogram of the SHSH, by default the madogram,
- `OrientationCorrelations`: three-point correlations of the SHSH, like the phase descriptor `Correlations`,
- `OrientationFFTCorrelations` and `OrientationFFTCrossCorrelations`: two-point auto- and cross-correlations of the SHSH, computed by FFT.

Orientation descriptors cannot be combined with phase descriptors.

### Weights of the orientation descriptors

The values of the descriptors differ by orders of magnitude, but MCRpy normalizes the weights by the size of each descriptor, see [Descriptor weights](#descriptor-weights). The default `1` for each descriptor is therefore a good starting point.
If the grain shape is not reproduced well, increase the weight of the `OrientationThreePointVariogram`, for example with `--descriptor_weights 1 2 1 1` in the example above. If the texture deviates, decrease it.

### Orientations from 2D to 3D

If all sections of the material look alike, one map is sufficient: Add `--add_dimension 128 --no_raw_data` to the first example. The added dimension must equal the size of the map. Otherwise, use three orthogonal sections, which are characterized separately and then merged:

```python
import mcrpy

common = dict(
    descriptor_types=['OrientationTwoPointCorrelations', 'OrientationThreePointVariogram',
        'OrientationVariationMoments', 'OrientationDisorientationDistribution'],
    ori_repr='UnnormalizedQuaternion', symmetry='cubic', limit_to=8)

# sections normal to x, y and z with the array axes (y, z), (x, z) and (x, y)
sections = [mcrpy.Microstructure.from_npy(f, ori_repr='UnnormalizedQuaternion', symmetry='cubic')
    for f in ('section_x.npy', 'section_y.npy', 'section_z.npy')]
characterizations = [mcrpy.characterize(s, mcrpy.CharacterizationSettings(**common)) for s in sections]

settings = mcrpy.ReconstructionSettings(**common, optimizer_type='LBFGSGPU', jit_compile=True,
    use_multigrid_reconstruction=True, max_iter=2000, keep_raw_data=False)
convergence_data, volume = mcrpy.reconstruct(mcrpy.merge(characterizations), (128, 128, 128), settings=settings)
volume.save('volume.npy')
```

The order of the sections and of their axes matters, and the quaternions of all sections must refer to the same sample frame. A GPU is indispensable here: on an NVIDIA H100, a volume of `128x128x128` voxels takes about two hours and 3 GB of GPU memory with `limit_to=8`, and about three and a half hours and 4 GB with `limit_to=16`.

## Descriptors, optimizers and losses

Descriptors, optimizers and losses are plugins, chosen by name with `--descriptor_types`, `--optimizer_type` and `--loss_type`. The docstring of each plugin gives details and references.

**Phase descriptors**

| descriptors                                                                  | describe                                                                                      |
| ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `Correlations`, `TwoPointCorrelations`, `FFTCorrelations`              | three- or two-point auto-correlations of the phases                                           |
| `CrossCorrelations`, `FFTCrossCorrelations`                              | three- or two-point cross-correlations between the phases                                     |
| `FFTAutocovariance`                                                        | autocovariance                                                                                |
| `LineCorrelations`                                                         | `Correlations` only along the axes                                                          |
| `LinealPath`, `LinealPathApproximation`, `LineLinealPathApproximation` | lineal path function, its differentiable approximation, the approximation only along the axes |
| `SurfaceCorrelations`                                                      | two-point correlations of the phase boundaries                                                |
| `Variogram`                                                                | three-point variogram                                                                         |
| `GramMatrices`, `MultiPhaseGramMatrices`                                 | Gram matrices of the feature maps of the VGG-19 network                                       |
| `VolumeFractions`                                                          | volume fractions                                                                              |
| `Variation`, `SPB`, `DPB`, `TPB`                                     | phase boundary densities: variation, single-, dual- and triple-phase boundaries               |
| `FFTCorrelations3D`, `VolumeFractions3D`, `DPB3D`, `TPB3D`           | computed on the whole 3D volume instead of on its slices                                      |
| `Percolation3D`, `Tort3D`                                                | percolation and tortuosity in 3D                                                              |

`LinealPath`, `Percolation3D` and `Tort3D` are not differentiable, so they cannot be used with gradient-based optimizers.

**Orientation descriptors**: `ODFExpansion`, `OrientationTwoPointCorrelations`, `OrientationCorrelations`, `OrientationFFTCorrelations`, `OrientationFFTCrossCorrelations`, `OrientationTwoPointVariogram`, `OrientationThreePointVariogram`, `OrientationVariationMoments` and `OrientationDisorientationDistribution`, see [Orientation microstructures](#orientation-microstructures). Orientation descriptors cannot be combined with phase descriptors.

**Optimizers**

| optimizer                                                                        |                                                                                        |
| -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `LBFGSB`                                                                       | L-BFGS-B from SciPy (default)                                                          |
| `LBFGSGPU`                                                                     | L-BFGS-B with all vectors on the GPU, faster for large problems                        |
| `TNC`                                                                          | truncated Newton method from SciPy                                                     |
| `Adam`, `Adadelta`, `Adagrad`, `Adamax`, `Nadam`, `RMSprop`, `SGD` | optimizers from TensorFlow, with the step size `--learning_rate`                     |
| `SimulatedAnnealing`                                                           | Yeong-Torquato algorithm: swaps pixels and needs no gradient, for phases only          |
| `YTPost`                                                                       | `SimulatedAnnealing` that only swaps pixels at phase boundaries, for post-processing |

**Losses**: `MSE` (default), `SSE`, `RMS`, `L1` and `L2`.

## Extending MCRpy by plugins

Besides normal code contribution by merge request - which is always welcome - you can extend MCRpy very simply by writing plugins for microstructure descriptors, optimizers and loss functions. The currently available descriptors, optimizers and losses are also plugins, so you can read this code to see how it's done. As a simple example, here is the descriptor plugin for the volume fraction:

```python
import tensorflow as tf
from mcrpy.src import descriptor_factory
from mcrpy.descriptors.Descriptor import Descriptor

class VolumeFractions(Descriptor):
    is_differentiable = True

    @staticmethod
    def make_singlephase_descriptor(**kwargs) -> callable:

        @tf.function
        def compute_descriptor(indicator_function: tf.Tensor) -> tf.Tensor:
            return tf.math.reduce_mean(indicator_function)
        return compute_descriptor

def register() -> None:
    descriptor_factory.register("VolumeFractions", VolumeFractions)
```

For visualization, the standard behavior is that a bar plot is made for low-dimensional descriptors and a heatmap is made for high-dimensional descriptors. You can change this by overriding `Descriptor.visualize_subplot` in your plugin. See `descriptors/Correlations.py` for an example.

## Related Projects

### DRAGen

<p align="center"><img src="images/Drache.png" height="100" alt="DRAGen dragon"> </img></p>

For fast RVE generation in the context of metallic materials, we recommend [DRAGen](https://github.com/ibf-RWTH/DRAGen/tree/master) (Discrete RVE Automation and Generation). DRAGen is based on a cellular automaton-like growth of grains from seed points which are placed using a random sequential addition algorithm. Furthermore, meshes can be generated and exported to simulation input files.

### DAMASK

<p align="center"><img src="images/DAMASK_banner.png" height="100" alt="DAMASK banner"> </img></p>

For simulating the reconstructed 3D microstructures, we recommend [DAMASK](https://damask.mpie.de/index.html) (Düsseldorf Advanced Materials Simulation Kit). Its highly efficient Fourier solvers circumvent the need for meshing the microstructure. You can directly export a reconstructed microstructure from its Numpy file to DAMASK using the following code:

```python
import numpy as np
import damask

def to_damask(filename: str):
    assert filename.endswith('.npy')
    ms = np.load(filename)
    grid = (1, 1, 1)
    damask_grid = damask.Grid(ms, grid)
    damask_grid.save(filename[:-4])
```

For this, you need to have the [DAMASK Python package](https://damask.mpie.de/installation/pypi.html) installed, ideally in a separate virtual environment.

## Information

This code has been written by [Paul Seibert](https://www.researchgate.net/profile/Paul-Seibert) and [Alexander Rassloff](https://www.researchgate.net/profile/Alexander-Rassloff) in the lab of [Markus Kaestner](https://www.researchgate.net/profile/Markus-Kaestner) at the [institute of solid mechanics](https://tu-dresden.de/ing/maschinenwesen/ifkm/nefm), TU Dresden, Germany.
The orientation features were added by [Paul Seibert](https://www.researchgate.net/profile/Paul-Seibert) and [Ali R. Safi](https://www.researchgate.net/profile/Ali-Safi-3) (Helmholtz-Zentrum Hereon, Germany).

The work was partially funded by the DFG with the grants KA 3309/17-1 and KA 3309/18-1.

The following papers describe this work in different ways:

* Central idea and the differentiable extension of n-point correlations: [Seibert et al., Reconstructing random heterogeneous media through differentiable optimization, COMMAT, 2021](https://www.sciencedirect.com/science/article/abs/pii/S0927025621001804)
* Extension to 3D: [Seibert et al., Descriptor-based reconstruction of three-dimensional microstructures through gradient-based optimization, Acta Materialia, 2022](https://www.sciencedirect.com/science/article/abs/pii/S1359645422000520)
* MCRpy as a library: [Seibert et al., Microstructure Characterization and Reconstruction in Python: MCRpy, IMMJ, 2022](https://link.springer.com/article/10.1007/s40192-022-00273-4)
* Validation of MCRpy and introduction of post-processing: [Seibert et al., Two-stage 2D-to-3D reconstruction of realistic microstructures: Implementation and numerical validation by effective properties, CMAME, 2023](https://www.sciencedirect.com/science/article/abs/pii/S0045782523002220)
* Orientation microstructures: [Safi et al., Generative reconstruction of 2D and 3D polycrystalline microstructures using symmetrized hyperspherical harmonics, Acta Materialia, 2026](https://doi.org/10.1016/j.actamat.2026.123004)

All works are also available as pre-prints on arXiv.

Please cite at least one of these sources if you use MCRpy in your work.

## Image credits

Some images are taken from [our publications](https://link.springer.com/article/10.1007/s40192-022-00273-4).

## License

MCRpy is published under the [Apache 2.0 license](http://www.apache.org/licenses/LICENSE-2.0).
