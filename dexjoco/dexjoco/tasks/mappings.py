from .bimanual_assembly.config import GearSingleArmTaskConfig
from .bimanual_assembly.config import SingleArmTaskConfig
from .bimanual_assembly.config import TaskConfig as BimanualAssemblyConfig


CONFIG_MAPPING = {
    "bimanual_assembly": BimanualAssemblyConfig,
    "bimanual_assembly_single": SingleArmTaskConfig,
    "gear_assembly_single": GearSingleArmTaskConfig,
}
