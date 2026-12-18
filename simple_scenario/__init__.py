from loguru import logger
import sys

# Only replace the default handler of loguru. If it is missing, the application has set up its own logging.
try:
    logger.remove(0)
except ValueError:
    pass
else:
    logger.add(sys.stdout, level="WARNING")

from ._check_extra_availability import CR_AVAILABLE, LXD_AVAILABLE
from .ego_configuration import EgoConfiguration
from .from_data_config_error import FromDataConfigError
from .position import Position
from .scenario import Scenario
from .vehicle import Vehicle

if CR_AVAILABLE:
    from .lanelet_network_wrapper import LaneletNetworkWrapper
