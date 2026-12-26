from krita import Krita, DockWidgetFactory, DockWidgetFactoryBase

from .docker import ColorPickerDocker

Krita.instance().addDockWidgetFactory(
    DockWidgetFactory("color_picker_docker", DockWidgetFactoryBase.DockRight, ColorPickerDocker)
)
