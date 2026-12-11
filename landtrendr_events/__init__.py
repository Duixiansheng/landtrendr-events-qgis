def classFactory(iface):
    from qgis.core import QgsApplication
    from .provider import EventProvider

    class LandTrendrEventsPlugin:
        def __init__(self):
            self.provider = EventProvider()

        def initGui(self):
            QgsApplication.processingRegistry().addProvider(self.provider)

        def unload(self):
            QgsApplication.processingRegistry().removeProvider(self.provider)

    return LandTrendrEventsPlugin()
