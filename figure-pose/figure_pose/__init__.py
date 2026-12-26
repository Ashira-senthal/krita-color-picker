"""Krita plugin: 3D figure pose reference docker."""
import traceback

try:  # registration only works inside Krita; the core modules stay importable for tests
    from krita import Krita, DockWidgetFactory, DockWidgetFactoryBase
    from .docker import PoseDocker

    Krita.instance().addDockWidgetFactory(
        DockWidgetFactory("figure_pose_docker",
                          DockWidgetFactoryBase.DockPosition.DockRight, PoseDocker)
    )
except ImportError:
    pass
except Exception as _e:  # pragma: no cover - only happens inside Krita
    try:
        with open("/tmp/figure_pose_init.log", "w") as _f:
            _f.write("FAILED: %r\n%s\n" % (_e, traceback.format_exc()))
    except Exception:
        pass
