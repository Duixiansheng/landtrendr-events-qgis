# LandTrendr Events Preview

Segment annual spectral index GeoTIFFs and extract the strongest gain or loss per pixel in QGIS Processing.

Open **LandTrendr Events → Segment annual Landsat index stack**. Choose a stack with one band per year, named `YYYY` or `yrYYYY` in increasing order. Mark missing observations with GeoTIFF NoData. Select loss for indices that decrease during disturbance (such as NDVI) or gain for indices that increase. The output is a sparse vertex GeoTIFF. The QGIS Python environment needs NumPy, GDAL and SciPy for this tool.

Open **LandTrendr Events → Extract strongest LandTrendr event**. Select a GeoTIFF with one band per year, integer years in band descriptions, fitted values at vertices, and NoData at all other cells. Choose a direction and minimum magnitude and duration. Magnitude uses the input units.

The output has six bands in order. They contain the start vertex year, first change year, end vertex year, magnitude, duration and magnitude per year. The first change year is the start vertex year plus one. For equal magnitudes, the earlier segment wins. Cells without a qualifying event contain NoData.

The segmentation follows [Kennedy, Yang and Cohen (2010)](https://doi.org/10.1016/j.rse.2010.07.008). IDL compatibility rules were cross-checked against the [Zeit 3.10.0 reference implementation](https://github.com/sacridini/zeit-cdts/blob/f5397c2e79d3d570ffe4269de00806fa902507a0/rust/zeit-core/src/landtrendr.rs). Version 0.1.1 passed 14 frozen IDL cases. On the 40-year Rondônia example, 65,126 of 65,395 eligible pixels had the same full set of vertex years as Zeit on identical inputs.

License: GPL-3.0-or-later. See `LICENSE`.
