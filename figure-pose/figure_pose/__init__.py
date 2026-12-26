"""Krita plugin: 3D figure pose reference docker."""
try:  # registration only works inside Krita; the core modules stay importable for tests
    from krita import Krita, DockWidgetFactory, DockWidgetFactoryBase
    from .docker import PoseDocker

    Krita.instance().addDockWidgetFactory(
        DockWidgetFactory("figure_pose_docker", DockWidgetFactoryBase.DockRight, PoseDocker)
    )
except ImportError:
    pass
