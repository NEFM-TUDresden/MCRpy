# Synthetic structures
The example microstructures given herein where the filename starts with "pymks_" are generated from the Python package [pyMKS](https://materialsinnovation.github.io/pymks/index.html), which is licensed under the following MIT license:

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

# Real structures
All example microstructures where the filename does **not** start with "pymks_" or "ebsd_" are taken from [Li et al., 2018](https://www.nature.com/articles/s41598-018-31571-7) and are licensed under [Creative Commons 4.0](https://creativecommons.org/licenses/by/4.0/). The images have been resized and cropped to different resolutions.

# EBSD data
`ebsd_almn_128x128_Cubic_UnnormalizedQuaternion.npy` is a part of an EBSD map of a cold-rolled Al-Mn alloy after annealing up to 300 °C, published by [Ånes et al., 2022](https://doi.org/10.5281/zenodo.7383087) under [Creative Commons 4.0](https://creativecommons.org/licenses/by/4.0/) and described in [Ånes et al., 2023](https://doi.org/10.1016/j.actamat.2023.118761). The data was modified: points that were not indexed and grains with fewer than 10 points were filled from the neighboring grains, and the map was cropped to 128x128 pixels with a pixel size of 0.1 µm.
