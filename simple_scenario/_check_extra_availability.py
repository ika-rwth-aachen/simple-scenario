from importlib.util import find_spec

# Check extra availability
# commonroad extra
try:
    import commonroad
    import commonroad_clcs
    import commonroad_dc
    import shapely

    CR_AVAILABLE = True
except ModuleNotFoundError:
    CR_AVAILABLE = False

# lxd extra
# Do not import it here, because lxd_io replaces the logging handlers of the application
LXD_AVAILABLE = find_spec("lxd_io") is not None
