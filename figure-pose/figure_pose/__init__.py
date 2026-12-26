"""Krita plugin: 3D figure pose reference docker."""
import os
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
except Exception:
    # A failed registration otherwise leaves the docker silently missing, which
    # is indistinguishable from "the plugin is not enabled".
    try:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(
            os.path.expanduser("~"), ".local", "share")
        folder = os.path.join(base, "krita", "figure_pose")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "plugin_error.log")
        with open(path, "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        print("figure_pose: registration failed, see %s" % path)
    except Exception:
        print(traceback.format_exc())
