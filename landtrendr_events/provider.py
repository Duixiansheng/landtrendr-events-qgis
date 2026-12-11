"""QGIS Processing tools for LandTrendr segmentation and event extraction."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory

from osgeo import gdal
from qgis.core import (
    QgsProcessingAlgorithm, QgsProcessingException, QgsProcessingParameterEnum,
    QgsProcessingParameterNumber, QgsProcessingParameterRasterDestination,
    QgsProcessingParameterRasterLayer, QgsProcessingProvider,
)

from .landtrendr_raster import write_event_raster, write_vertex_raster


class EventProvider(QgsProcessingProvider):
    def id(self):
        return "landtrendrevents"

    def name(self):
        return "LandTrendr Events"

    def loadAlgorithms(self):
        self.addAlgorithm(StrongestEvent())
        self.addAlgorithm(SegmentAnnualStack())


class GeoTiffAlgorithm(QgsProcessingAlgorithm):
    def processAlgorithm(self, parameters, context, feedback):
        layer = self.parameterAsRasterLayer(parameters, "INPUT", context)
        if layer is None or layer.providerType() != "gdal":
            raise QgsProcessingException("Select a GDAL raster layer backed by a GeoTIFF.")
        destination = Path(self.parameterAsOutputLayer(parameters, "OUTPUT", context))
        if destination.suffix.lower() not in {".tif", ".tiff"}:
            raise QgsProcessingException("Choose a .tif or .tiff output.")
        if destination.resolve() == Path(layer.source()).resolve():
            raise QgsProcessingException("Choose an output distinct from the input.")

        def update_progress(done, total):
            if feedback.isCanceled():
                raise QgsProcessingException("Processing canceled.")
            feedback.setProgress(done / total * 100)

        try:
            source = gdal.Open(layer.source())
            if source is None or source.GetDriver().ShortName != "GTiff":
                raise QgsProcessingException("The input must be a GeoTIFF.")
            with source, TemporaryDirectory(dir=destination.parent) as folder:
                staged = Path(folder) / "result.tif"
                self.write_output(source, staged, parameters, context, update_progress)
                staged.replace(destination)
        except (RuntimeError, OSError, ValueError) as exc:
            raise QgsProcessingException(str(exc)) from exc
        return {"OUTPUT": str(destination)}


class StrongestEvent(GeoTiffAlgorithm):
    def name(self):
        return "strongestevent"

    def displayName(self):
        return "Extract strongest LandTrendr event"

    def createInstance(self):
        return StrongestEvent()

    def shortHelpString(self):
        return (
            "Extract the greatest loss or gain per pixel. The input must be a sparse vertex "
            "GeoTIFF with increasing integer year labels, vertex values in the original units, "
            "and NoData elsewhere. The six output bands contain start vertex year, first "
            "change year, end vertex year, magnitude, duration and magnitude per year. "
            "If two changes have equal magnitude, the earlier one is selected."
        )

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer("INPUT", "Annual vertex GeoTIFF"))
        self.addParameter(QgsProcessingParameterEnum("DIRECTION", "Direction", ["Loss", "Gain"]))
        self.addParameter(QgsProcessingParameterNumber(
            "MAGNITUDE", "Minimum magnitude (input units)", QgsProcessingParameterNumber.Double,
            defaultValue=0.0, minValue=0.0,
        ))
        self.addParameter(QgsProcessingParameterNumber(
            "DURATION", "Minimum duration (years)", QgsProcessingParameterNumber.Integer,
            defaultValue=1, minValue=1,
        ))
        self.addParameter(QgsProcessingParameterRasterDestination("OUTPUT", "Events GeoTIFF"))

    def write_output(self, source, destination, parameters, context, progress):
        direction = ("loss", "gain")[self.parameterAsEnum(parameters, "DIRECTION", context)]
        magnitude = self.parameterAsDouble(parameters, "MAGNITUDE", context)
        duration = self.parameterAsInt(parameters, "DURATION", context)
        write_event_raster(source, destination, direction, magnitude, duration, progress)


class SegmentAnnualStack(GeoTiffAlgorithm):
    def name(self):
        return "segmentannualstack"

    def displayName(self):
        return "Segment annual Landsat index stack"

    def createInstance(self):
        return SegmentAnnualStack()

    def shortHelpString(self):
        return ("Fit a LandTrendr trajectory per pixel. Use an annual index GeoTIFF with increasing "
                "bands labelled as YYYY or yrYYYY. Pixels with fewer than six valid observations "
                "remain NoData. The output records vertex values in the original units. "
                "SciPy must be available in QGIS Python.")

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer("INPUT", "Annual spectral index GeoTIFF"))
        self.addParameter(QgsProcessingParameterEnum("DIRECTION", "Disturbance direction", ["Loss", "Gain"]))
        self.addParameter(QgsProcessingParameterNumber(
            "SEGMENTS", "Maximum segments", QgsProcessingParameterNumber.Integer,
            defaultValue=6, minValue=1, maxValue=20,
        ))
        self.addParameter(QgsProcessingParameterNumber(
            "SPIKE", "Spike threshold (1 disables dampening)", QgsProcessingParameterNumber.Double,
            defaultValue=0.9, minValue=0.0, maxValue=1.0,
        ))
        self.addParameter(QgsProcessingParameterRasterDestination("OUTPUT", "Vertex GeoTIFF"))

    def write_output(self, source, destination, parameters, context, progress):
        try:
            from .landtrendr_trajectory import fit_trajectory
        except ImportError as exc:
            raise QgsProcessingException("Segmentation requires SciPy in the QGIS Python environment.") from exc
        years = []
        for index in range(1, source.RasterCount + 1):
            label = source.GetRasterBand(index).GetDescription()
            match = re.fullmatch(r"(?:yr)?(\d{4})", label.strip(), re.IGNORECASE)
            if not match:
                raise QgsProcessingException(f"Band {index} needs a year label such as 2020 or yr2020.")
            years.append(int(match[1]))
        if len(years) < 6:
            raise QgsProcessingException("At least six annual bands are required.")
        modifier = (-1, 1)[self.parameterAsEnum(parameters, "DIRECTION", context)]
        segments = self.parameterAsInt(parameters, "SEGMENTS", context)
        spike = self.parameterAsDouble(parameters, "SPIKE", context)

        def fit(times, observations):
            knots, values = fit_trajectory(times, observations, max_segments=segments,
                                          modifier=modifier, spike_threshold=spike)
            return [{"year": year, "value": value} for year, value in zip(knots, values)]

        write_vertex_raster(source, destination, years, fit, row_finished=progress)
