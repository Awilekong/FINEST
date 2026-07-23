from .bimanual_assembly_config import SingleArmTaskConfig
from .bimanual_assembly_config import TaskConfig as BimanualAssemblyConfig
from .specialized_insertion_config import (
    ChargerInsertionTaskConfig,
    GearInsertionTaskConfig,
)


CONFIG_MAPPING = {
    "bimanual_assembly": BimanualAssemblyConfig,
    "bimanual_assembly_single": SingleArmTaskConfig,
    "charger_insertion_single": ChargerInsertionTaskConfig,
    "gear_insertion_single": GearInsertionTaskConfig,
}
