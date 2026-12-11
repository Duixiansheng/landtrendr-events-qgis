"""Raster I/O for testing annual LandTrendr fits against reference cases."""

import numpy as np
from osgeo import gdal


EVENT_BANDS = ("start_vertex_year", "first_change_year", "end_vertex_year",
               "magnitude", "duration_years", "magnitude_per_year")


def strongest_event_row(years, values, direction, minimum_magnitude, minimum_duration):
    """Find the largest qualifying segment at each pixel, breaking ties by earliest start."""
    width = values.shape[1]
    result = np.full((len(EVENT_BANDS), width), np.nan)
    previous_year = np.full(width, np.nan)
    previous_value = np.full(width, np.nan)
    best_magnitude = np.zeros(width)
    sign = -1 if direction == "loss" else 1
    for year, current_value in zip(years, values):
        present = np.isfinite(current_value)
        magnitude = sign * (current_value - previous_value)
        duration = year - previous_year
        selected = present & (duration >= minimum_duration) & (magnitude >= minimum_magnitude)
        selected &= magnitude > best_magnitude
        best_magnitude[selected] = magnitude[selected]
        result[0, selected] = previous_year[selected]
        result[1, selected] = previous_year[selected] + 1
        result[2, selected] = year
        result[3, selected] = magnitude[selected]
        result[4, selected] = duration[selected]
        result[5, selected] = magnitude[selected] / duration[selected]
        previous_year[present] = year
        previous_value[present] = current_value[present]
    return result


def write_event_raster(source, destination, direction="loss", minimum_magnitude=0.0, minimum_duration=1, row_finished=None):
    """Write six GeoTIFF bands summarizing the greatest loss or gain per pixel."""
    if direction not in {"loss", "gain"}:
        raise ValueError("Direction must be loss or gain")
    if not np.isfinite(minimum_magnitude) or minimum_magnitude < 0 or minimum_duration < 1:
        raise ValueError("Magnitude must be finite and nonnegative, duration at least one year")
    input_bands = [source.GetRasterBand(i + 1) for i in range(source.RasterCount)]
    try:
        years = [int(band.GetDescription()) for band in input_bands]
    except ValueError as exc:
        raise ValueError("The vertex raster must label each band with its integer year") from exc
    if len(years) < 2 or any(first >= second for first, second in zip(years, years[1:])):
        raise ValueError("At least two strictly increasing band years are required")
    width, height = source.RasterXSize, source.RasterYSize
    output = gdal.GetDriverByName("GTiff").Create(
        str(destination), width, height, len(EVENT_BANDS), gdal.GDT_Float64,
        options=["COMPRESS=DEFLATE", "PREDICTOR=3"],
    )
    if output is None:
        raise OSError(f"Could not create {destination}")
    masks = [band.GetMaskBand() for band in input_bands]
    with output:
        transform = source.GetGeoTransform(can_return_null=True)
        if transform is not None:
            output.SetGeoTransform(transform)
        output.SetProjection(source.GetProjection())
        output.SetMetadataItem("EVENT_DIRECTION", direction)
        output_bands = [output.GetRasterBand(i + 1) for i in range(len(EVENT_BANDS))]
        for name, band in zip(EVENT_BANDS, output_bands):
            band.SetDescription(name)
            band.SetNoDataValue(float("nan"))
        for row in range(height):
            values = np.stack([band.ReadAsArray(0, row, width, 1).ravel() for band in input_bands]).astype(float)
            valid = np.stack([mask.ReadAsArray(0, row, width, 1).ravel() for mask in masks])
            values[valid == 0] = np.nan
            events = strongest_event_row(years, values, direction, minimum_magnitude, minimum_duration)
            for band, row_values in zip(output_bands, events):
                if band.WriteArray(row_values.reshape(1, -1), 0, row) != gdal.CE_None:
                    raise OSError(f"Could not write event row {row} to {destination}")
            if row_finished is not None:
                row_finished(row + 1, height)


def write_vertex_raster(source, destination, years, fit, minimum_observations=6, row_finished=None):
    """Write sparse vertex values to yearly GeoTIFF bands in original units."""
    years = np.asarray(years)
    if years.ndim != 1 or len(years) != source.RasterCount:
        raise ValueError("Provide one year per input band")
    if not np.issubdtype(years.dtype, np.integer) or np.any(np.diff(years) <= 0):
        raise ValueError("Band years must be strictly increasing integers")
    if minimum_observations < 2:
        raise ValueError("At least two observations are required")

    width, height = source.RasterXSize, source.RasterYSize
    output = gdal.GetDriverByName("GTiff").Create(
        str(destination), width, height, len(years), gdal.GDT_Float64,
        options=["COMPRESS=DEFLATE", "PREDICTOR=3", "BIGTIFF=IF_SAFER"],
    )
    if output is None:
        raise OSError(f"Could not create {destination}")
    with output:
        transform = source.GetGeoTransform(can_return_null=True)
        if transform is not None:
            output.SetGeoTransform(transform)
        output.SetProjection(source.GetProjection())
        input_bands = [source.GetRasterBand(i + 1) for i in range(len(years))]
        masks = [band.GetMaskBand() for band in input_bands]
        output_bands = [output.GetRasterBand(i + 1) for i in range(len(years))]
        year_index = dict(zip(years, range(len(years))))
        for year, band in zip(years, output_bands):
            band.SetDescription(str(year))
            band.SetNoDataValue(float("nan"))
        for row in range(height):
            series = np.stack([
                band.ReadAsArray(0, row, width, 1).ravel()
                for band in input_bands
            ]).astype(np.float64)
            valid = np.stack([mask.ReadAsArray(0, row, width, 1).ravel() for mask in masks])
            series[(valid == 0) | ~np.isfinite(series)] = np.nan
            values = np.full_like(series, np.nan)
            for column in np.flatnonzero(np.isfinite(series).sum(axis=0) >= minimum_observations):
                for vertex in fit(years, series[:, column]):
                    values[year_index[vertex["year"]], column] = vertex["value"]
            for band, row_values in zip(output_bands, values):
                if band.WriteArray(row_values.reshape(1, -1), 0, row) != gdal.CE_None:
                    raise OSError(f"Could not write row {row} to {destination}")
            if row_finished is not None:
                row_finished(row + 1, height)
