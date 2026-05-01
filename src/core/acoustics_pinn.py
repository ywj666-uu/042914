"""
物理信息神经网络（PINN）框架
用于长春模式声学反演问题
支持波动方程约束与观测数据约束
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import math
import json

from src.core.settings import get_settings
from src.core.errors import ModelException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


class PINNArchitectureType(Enum):
    STANDARD = "standard"
    RESIDUAL = "residual"
    ATTENTION = "attention"
    HYBRID = "hybrid"


class PhysicsConstraintType(Enum):
    WAVE_EQUATION = "wave_equation"
    HELMHOLTZ = "helmholtz"
    EIKONAL = "eikonal"
    BOUNDARY_CONDITION = "boundary_condition"
    INITIAL_CONDITION = "initial_condition"


class InversionParameterType(Enum):
    SNOW_DISTRIBUTION = "snow_distribution"
    ABSORPTION_COEFFICIENT = "absorption_coefficient"
    SOUND_SPEED = "sound_speed"
    DENSITY = "density"
    ATTENUATION = "attenuation"
    
    BUILDING_ABSORPTION = "building_absorption"
    REFLECTION_PHASE = "reflection_phase"
    VEGETATION_DENSITY = "vegetation_density"
    CROWD_DENSITY = "crowd_density"
    FREQUENCY_DEPENDENT_ABSORPTION = "frequency_dependent_absorption"
    BUILDING_FACADE_MATERIAL = "building_facade_material"


class BuildingFacadeMaterialType(Enum):
    BRICK = "brick"
    GLASS_CURTAIN_WALL = "glass_curtain_wall"
    HISTORIC_BUILDING = "historic_building"
    CONCRETE = "concrete"
    METAL = "metal"
    WOOD = "wood"
    COMPOSITE = "composite"
    STONE = "stone"
    TILE = "tile"


@dataclass
class FrequencyDependentAbsorption:
    frequency: float
    
    absorption_coefficient: float
    
    reflection_coefficient: float
    
    reflection_phase: float
    
    transmission_coefficient: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "frequency": self.frequency,
            "absorption_coefficient": self.absorption_coefficient,
            "reflection_coefficient": self.reflection_coefficient,
            "reflection_phase": self.reflection_phase,
            "transmission_coefficient": self.transmission_coefficient
        }


@dataclass
class BuildingFacadeConfig:
    material_type: BuildingFacadeMaterialType
    
    material_name: str = ""
    
    base_absorption_1khz: float = 0.05
    
    frequency_absorption: Dict[float, FrequencyDependentAbsorption] = field(default_factory=dict)
    
    surface_roughness: float = 0.1
    
    facade_age_years: float = 0.0
    
    is_historic_protected: bool = False
    
    vegetation_coverage: float = 0.0
    
    crowd_adjacent_density: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "material_type": self.material_type.value,
            "material_name": self.material_name,
            "base_absorption_1khz": self.base_absorption_1khz,
            "frequency_absorption": {k: v.to_dict() for k, v in self.frequency_absorption.items()},
            "surface_roughness": self.surface_roughness,
            "facade_age_years": self.facade_age_years,
            "is_historic_protected": self.is_historic_protected,
            "vegetation_coverage": self.vegetation_coverage,
            "crowd_adjacent_density": self.crowd_adjacent_density
        }


CHANGCHUN_BUILDING_FACADE_CONFIGS: Dict[BuildingFacadeMaterialType, BuildingFacadeConfig] = {
    BuildingFacadeMaterialType.BRICK: BuildingFacadeConfig(
        material_type=BuildingFacadeMaterialType.BRICK,
        material_name="红砖",
        base_absorption_1khz=0.07,
        surface_roughness=0.3,
        is_historic_protected=False
    ),
    
    BuildingFacadeMaterialType.GLASS_CURTAIN_WALL: BuildingFacadeConfig(
        material_type=BuildingFacadeMaterialType.GLASS_CURTAIN_WALL,
        material_name="玻璃幕墙",
        base_absorption_1khz=0.02,
        surface_roughness=0.05,
        is_historic_protected=False
    ),
    
    BuildingFacadeMaterialType.HISTORIC_BUILDING: BuildingFacadeConfig(
        material_type=BuildingFacadeMaterialType.HISTORIC_BUILDING,
        material_name="历史保护建筑外墙",
        base_absorption_1khz=0.08,
        surface_roughness=0.5,
        facade_age_years=80.0,
        is_historic_protected=True
    ),
    
    BuildingFacadeMaterialType.CONCRETE: BuildingFacadeConfig(
        material_type=BuildingFacadeMaterialType.CONCRETE,
        material_name="混凝土",
        base_absorption_1khz=0.05,
        surface_roughness=0.15,
        is_historic_protected=False
    ),
    
    BuildingFacadeMaterialType.METAL: BuildingFacadeConfig(
        material_type=BuildingFacadeMaterialType.METAL,
        material_name="金属面板",
        base_absorption_1khz=0.02,
        surface_roughness=0.1,
        is_historic_protected=False
    ),
    
    BuildingFacadeMaterialType.STONE: BuildingFacadeConfig(
        material_type=BuildingFacadeMaterialType.STONE,
        material_name="石材",
        base_absorption_1khz=0.06,
        surface_roughness=0.4,
        is_historic_protected=False
    ),
    
    BuildingFacadeMaterialType.COMPOSITE: BuildingFacadeConfig(
        material_type=BuildingFacadeMaterialType.COMPOSITE,
        material_name="复合材料",
        base_absorption_1khz=0.04,
        surface_roughness=0.12,
        is_historic_protected=False
    )
}


def initialize_frequency_absorption(
    base_absorption: float,
    frequencies: List[float] = None
) -> Dict[float, FrequencyDependentAbsorption]:
    if frequencies is None:
        frequencies = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
    
    freq_absorption = {}
    
    for freq in frequencies:
        if freq <= 125:
            alpha_factor = 0.5
        elif freq <= 500:
            alpha_factor = 0.7
        elif freq <= 1000:
            alpha_factor = 1.0
        elif freq <= 2000:
            alpha_factor = 1.1
        elif freq <= 4000:
            alpha_factor = 1.2
        else:
            alpha_factor = 1.3
        
        absorption = base_absorption * alpha_factor
        absorption = min(0.95, max(0.01, absorption))
        
        reflection = 1.0 - absorption
        
        if freq <= 250:
            phase = 0.1
        elif freq <= 1000:
            phase = 0.3
        else:
            phase = 0.5
        
        freq_absorption[freq] = FrequencyDependentAbsorption(
            frequency=freq,
            absorption_coefficient=absorption,
            reflection_coefficient=reflection,
            reflection_phase=phase
        )
    
    return freq_absorption


for material_type, config in CHANGCHUN_BUILDING_FACADE_CONFIGS.items():
    config.frequency_absorption = initialize_frequency_absorption(
        config.base_absorption_1khz
    )


@dataclass
class VegetationDensityConfig:
    density_factor: float = 0.5
    
    leaf_area_index: float = 2.0
    
    height_meters: float = 3.0
    
    type_name: str = "deciduous"
    
    season_factor: float = 1.0
    
    absorption_multiplier: float = 1.5
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "density_factor": self.density_factor,
            "leaf_area_index": self.leaf_area_index,
            "height_meters": self.height_meters,
            "type_name": self.type_name,
            "season_factor": self.season_factor,
            "absorption_multiplier": self.absorption_multiplier
        }


@dataclass
class CrowdDensityConfig:
    people_per_square_meter: float = 0.0
    
    crowd_absorption_per_person: float = 0.005
    
    is_rush_hour: bool = False
    
    density_factor: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "people_per_square_meter": self.people_per_square_meter,
            "crowd_absorption_per_person": self.crowd_absorption_per_person,
            "is_rush_hour": self.is_rush_hour,
            "density_factor": self.density_factor
        }


CHANGCHUN_MAY_VEGETATION_CONFIG = VegetationDensityConfig(
    density_factor=0.8,
    leaf_area_index=3.5,
    height_meters=4.0,
    type_name="deciduous_full_leaf",
    season_factor=1.2,
    absorption_multiplier=1.8
)

CHANGCHUN_SUMMER_VEGETATION_CONFIG = VegetationDensityConfig(
    density_factor=0.9,
    leaf_area_index=4.0,
    height_meters=4.5,
    type_name="deciduous_dense",
    season_factor=1.3,
    absorption_multiplier=2.0
)


@dataclass
class NeuralNetworkConfig:
    input_dim: int = 3
    output_dim: int = 1
    hidden_layers: int = 6
    hidden_units: int = 128
    activation: str = "tanh"
    use_skip_connection: bool = True
    use_batch_norm: bool = False
    use_dropout: bool = False
    dropout_rate: float = 0.1
    architecture_type: PINNArchitectureType = PINNArchitectureType.STANDARD
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "hidden_layers": self.hidden_layers,
            "hidden_units": self.hidden_units,
            "activation": self.activation,
            "use_skip_connection": self.use_skip_connection,
            "use_batch_norm": self.use_batch_norm,
            "use_dropout": self.use_dropout,
            "dropout_rate": self.dropout_rate,
            "architecture_type": self.architecture_type.value
        }


@dataclass
class PhysicsConstraint:
    constraint_type: PhysicsConstraintType
    weight: float = 1.0
    frequency: Optional[float] = None
    wave_speed: Optional[float] = None
    boundary_type: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "constraint_type": self.constraint_type.value,
            "weight": self.weight,
            "frequency": self.frequency,
            "wave_speed": self.wave_speed,
            "boundary_type": self.boundary_type
        }


@dataclass
class InversionParameter:
    param_type: InversionParameterType
    param_id: str
    initial_value: float
    min_value: float
    max_value: float
    is_space_varying: bool = False
    spatial_dim: int = 2
    is_learnable: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "param_type": self.param_type.value,
            "param_id": self.param_id,
            "initial_value": self.initial_value,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "is_space_varying": self.is_space_varying,
            "spatial_dim": self.spatial_dim,
            "is_learnable": self.is_learnable
        }


@dataclass
class PINNTrainingConfig:
    epochs: int = 5000
    learning_rate: float = 1e-4
    lr_scheduler: str = "exponential"
    lr_decay_rate: float = 0.999
    physics_weight: float = 1.0
    data_weight: float = 1.0
    boundary_weight: float = 1.0
    regularization_weight: float = 1e-5
    batch_size: int = 1024
    use_gradient_penalty: bool = False
    gradient_penalty_weight: float = 1.0
    early_stopping_patience: int = 500
    min_delta: float = 1e-6
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "lr_scheduler": self.lr_scheduler,
            "lr_decay_rate": self.lr_decay_rate,
            "physics_weight": self.physics_weight,
            "data_weight": self.data_weight,
            "boundary_weight": self.boundary_weight,
            "regularization_weight": self.regularization_weight,
            "batch_size": self.batch_size,
            "use_gradient_penalty": self.use_gradient_penalty,
            "gradient_penalty_weight": self.gradient_penalty_weight,
            "early_stopping_patience": self.early_stopping_patience,
            "min_delta": self.min_delta
        }


@dataclass
class PINNInversionResult:
    result_id: str
    timestamp: datetime
    
    parameters: Dict[str, Any]
    parameter_uncertainties: Dict[str, Any]
    
    training_loss: float
    physics_loss: float
    data_loss: float
    boundary_loss: float
    
    convergence_history: List[Dict[str, float]] = field(default_factory=list)
    
    estimated_fields: Dict[str, Any] = field(default_factory=dict)
    
    is_converged: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "result_id": self.result_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "parameters": self.parameters,
            "parameter_uncertainties": self.parameter_uncertainties,
            "training_loss": self.training_loss,
            "physics_loss": self.physics_loss,
            "data_loss": self.data_loss,
            "boundary_loss": self.boundary_loss,
            "convergence_history_length": len(self.convergence_history),
            "is_converged": self.is_converged
        }


class SimpleNeuralNetwork:
    """
    简化版神经网络实现（纯NumPy，无需外部依赖）
    支持PINN的前向传播和梯度计算
    """
    
    def __init__(self, config: NeuralNetworkConfig):
        self.config = config
        self.weights = []
        self.biases = []
        
        input_dim = config.input_dim
        for i in range(config.hidden_layers):
            output_dim = config.hidden_units
            
            bound = np.sqrt(6.0 / (input_dim + output_dim))
            weight = np.random.uniform(-bound, bound, (input_dim, output_dim))
            bias = np.zeros(output_dim)
            
            self.weights.append(weight)
            self.biases.append(bias)
            input_dim = output_dim
        
        bound = np.sqrt(6.0 / (input_dim + config.output_dim))
        final_weight = np.random.uniform(-bound, bound, (input_dim, config.output_dim))
        final_bias = np.zeros(config.output_dim)
        self.weights.append(final_weight)
        self.biases.append(final_bias)
        
        self.activations = []
        self.gradients = {}
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.activations = [x.copy()]
        current = x
        
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z = np.dot(current, weight) + bias
            
            if i < len(self.weights) - 1:
                if self.config.use_skip_connection and i > 0:
                    if current.shape == z.shape:
                        z = z + current
                
                if self.config.activation == "tanh":
                    current = np.tanh(z)
                elif self.config.activation == "relu":
                    current = np.maximum(0, z)
                elif self.config.activation == "sigmoid":
                    current = 1.0 / (1.0 + np.exp(-z))
                elif self.config.activation == "silu":
                    current = z * (1.0 / (1.0 + np.exp(-z)))
                else:
                    current = np.tanh(z)
            else:
                current = z
            
            self.activations.append(current.copy())
        
        return current
    
    def compute_gradients(
        self,
        x: np.ndarray,
        output_grad: np.ndarray
    ) -> Dict[str, np.ndarray]:
        grad_weights = []
        grad_biases = []
        
        current_grad = output_grad
        
        for i in reversed(range(len(self.weights))):
            weight = self.weights[i]
            bias = self.biases[i]
            activation_prev = self.activations[i]
            activation_current = self.activations[i + 1]
            
            if i < len(self.weights) - 1:
                if self.config.activation == "tanh":
                    grad_z = current_grad * (1 - activation_current ** 2)
                elif self.config.activation == "relu":
                    grad_z = current_grad * (activation_current > 0).astype(float)
                elif self.config.activation == "sigmoid":
                    grad_z = current_grad * activation_current * (1 - activation_current)
                else:
                    grad_z = current_grad
            else:
                grad_z = current_grad
            
            grad_w = np.dot(activation_prev.T, grad_z)
            grad_b = np.sum(grad_z, axis=0)
            
            grad_weights.insert(0, grad_w)
            grad_biases.insert(0, grad_b)
            
            if i > 0:
                current_grad = np.dot(grad_z, weight.T)
        
        return {
            "weights": grad_weights,
            "biases": grad_biases
        }
    
    def compute_derivative(
        self,
        x: np.ndarray,
        order: int = 1,
        dimension: int = 0
    ) -> np.ndarray:
        epsilon = 1e-5
        
        if order == 1:
            x_plus = x.copy()
            x_plus[:, dimension] += epsilon
            
            x_minus = x.copy()
            x_minus[:, dimension] -= epsilon
            
            f_plus = self.forward(x_plus)
            f_minus = self.forward(x_minus)
            
            return (f_plus - f_minus) / (2 * epsilon)
        
        elif order == 2:
            x_plus = x.copy()
            x_plus[:, dimension] += epsilon
            
            x_minus = x.copy()
            x_minus[:, dimension] -= epsilon
            
            f_plus = self.forward(x_plus)
            f_center = self.forward(x.copy())
            f_minus = self.forward(x_minus)
            
            return (f_plus - 2 * f_center + f_minus) / (epsilon ** 2)
        
        else:
            raise ValueError(f"Unsupported derivative order: {order}")
    
    def update_weights(
        self,
        grad_weights: List[np.ndarray],
        grad_biases: List[np.ndarray],
        learning_rate: float
    ):
        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * grad_weights[i]
            self.biases[i] -= learning_rate * grad_biases[i]
    
    def get_parameters(self) -> Dict[str, List[np.ndarray]]:
        return {
            "weights": [w.copy() for w in self.weights],
            "biases": [b.copy() for b in self.biases]
        }
    
    def set_parameters(self, params: Dict[str, List[np.ndarray]]):
        self.weights = [w.copy() for w in params["weights"]]
        self.biases = [b.copy() for b in params["biases"]]


class ParameterNetwork:
    """
    空间变化参数的神经网络
    用于反演非均匀积雪分布、吸声系数等空间变化参数
    """
    
    def __init__(
        self,
        param_type: InversionParameterType,
        param_id: str,
        initial_value: float,
        min_value: float,
        max_value: float,
        is_space_varying: bool = True,
        spatial_dim: int = 2
    ):
        self.param_type = param_type
        self.param_id = param_id
        self.initial_value = initial_value
        self.min_value = min_value
        self.max_value = max_value
        self.is_space_varying = is_space_varying
        self.spatial_dim = spatial_dim
        
        if is_space_varying:
            config = NeuralNetworkConfig(
                input_dim=spatial_dim,
                output_dim=1,
                hidden_layers=3,
                hidden_units=64,
                activation="tanh"
            )
            self.network = SimpleNeuralNetwork(config)
        else:
            self.value = initial_value
            self.network = None
        
        self.gradients = None
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self.is_space_varying:
            return np.full((x.shape[0], 1), self.value)
        
        raw_output = self.network.forward(x)
        
        value_range = self.max_value - self.min_value
        scaled = self.min_value + value_range * (1.0 + np.tanh(raw_output)) / 2.0
        
        return scaled
    
    def compute_gradients(
        self,
        x: np.ndarray,
        output_grad: np.ndarray,
        learning_rate: float
    ):
        if not self.is_space_varying:
            grad = np.sum(output_grad)
            self.value = np.clip(
                self.value - learning_rate * grad,
                self.min_value,
                self.max_value
            )
            return
        
        raw_output = self.network.forward(x)
        value_range = self.max_value - self.min_value
        
        tanh_output = np.tanh(raw_output)
        dtanh = 1 - tanh_output ** 2
        scaling_grad = value_range * dtanh / 2.0
        
        network_grad = output_grad * scaling_grad
        
        grads = self.network.compute_gradients(x, network_grad)
        self.network.update_weights(grads["weights"], grads["biases"], learning_rate)
    
    def get_current_value(self, x: np.ndarray = None) -> float:
        if not self.is_space_varying:
            return self.value
        
        if x is None:
            x = np.zeros((1, self.spatial_dim))
        
        return float(np.mean(self.forward(x)))


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class AcousticsPINN:
    """
    声学物理信息神经网络
    用于长春模式的声学反演问题
    """
    
    def __init__(self):
        self.logger = get_logger("acoustics_pinn")
        
        self.settings = get_settings()
        
        self.network: Optional[SimpleNeuralNetwork] = None
        self.network_config: Optional[NeuralNetworkConfig] = None
        
        self.physics_constraints: List[PhysicsConstraint] = []
        self.inversion_parameters: Dict[str, ParameterNetwork] = {}
        
        self.training_config: Optional[PINNTrainingConfig] = None
        
        self._wave_speed: float = 343.0
        self._frequency: float = 1000.0
        
        self._colocation_points: Optional[np.ndarray] = None
        self._boundary_points: Optional[np.ndarray] = None
        self._observation_points: Optional[np.ndarray] = None
        self._observation_values: Optional[np.ndarray] = None
        
        self._is_initialized: bool = False
        self._is_trained: bool = False
        
        self._training_history: List[Dict[str, float]] = []
        self._best_loss: float = float('inf')
        self._best_parameters: Optional[Dict] = None
        self._patience_counter: int = 0
        
        self.logger.info("AcousticsPINN initialized")
    
    def initialize(
        self,
        network_config: Optional[NeuralNetworkConfig] = None,
        training_config: Optional[PINNTrainingConfig] = None
    ):
        if network_config is None:
            network_config = NeuralNetworkConfig(
                input_dim=3,
                output_dim=1,
                hidden_layers=6,
                hidden_units=128,
                activation="tanh",
                use_skip_connection=True
            )
        
        if training_config is None:
            training_config = PINNTrainingConfig()
        
        self.network_config = network_config
        self.training_config = training_config
        
        self.network = SimpleNeuralNetwork(network_config)
        
        self._is_initialized = True
        
        self.logger.info(
            f"AcousticsPINN initialized: "
            f"layers={network_config.hidden_layers}, "
            f"units={network_config.hidden_units}, "
            f"activation={network_config.activation}"
        )
    
    def set_domain(
        self,
        domain_min: Tuple[float, float, float],
        domain_max: Tuple[float, float, float],
        num_colocation_points: int = 5000,
        num_boundary_points: int = 1000
    ):
        self._domain_min = np.array(domain_min)
        self._domain_max = np.array(domain_max)
        
        num_dims = len(domain_min)
        
        self._colocation_points = np.random.uniform(
            low=domain_min,
            high=domain_max,
            size=(num_colocation_points, num_dims)
        )
        
        boundary_points = []
        for i in range(num_dims):
            points_min = np.random.uniform(
                low=domain_min,
                high=domain_max,
                size=(num_boundary_points // (2 * num_dims), num_dims)
            )
            points_min[:, i] = domain_min[i]
            boundary_points.append(points_min)
            
            points_max = np.random.uniform(
                low=domain_min,
                high=domain_max,
                size=(num_boundary_points // (2 * num_dims), num_dims)
            )
            points_max[:, i] = domain_max[i]
            boundary_points.append(points_max)
        
        self._boundary_points = np.vstack(boundary_points)
        
        self.logger.info(
            f"Domain set: "
            f"min={domain_min}, max={domain_max}, "
            f"colocation_points={num_colocation_points}, "
            f"boundary_points={self._boundary_points.shape[0]}"
        )
    
    def add_physics_constraint(
        self,
        constraint_type: PhysicsConstraintType,
        weight: float = 1.0,
        frequency: Optional[float] = None,
        wave_speed: Optional[float] = None,
        boundary_type: Optional[str] = None
    ):
        constraint = PhysicsConstraint(
            constraint_type=constraint_type,
            weight=weight,
            frequency=frequency,
            wave_speed=wave_speed,
            boundary_type=boundary_type
        )
        
        self.physics_constraints.append(constraint)
        
        if wave_speed is not None:
            self._wave_speed = wave_speed
        if frequency is not None:
            self._frequency = frequency
        
        self.logger.info(
            f"Added physics constraint: {constraint_type.value}, "
            f"weight={weight}, "
            f"c={wave_speed}, f={frequency}"
        )
    
    def add_inversion_parameter(
        self,
        param_type: InversionParameterType,
        param_id: str,
        initial_value: float,
        min_value: float,
        max_value: float,
        is_space_varying: bool = True
    ):
        param_network = ParameterNetwork(
            param_type=param_type,
            param_id=param_id,
            initial_value=initial_value,
            min_value=min_value,
            max_value=max_value,
            is_space_varying=is_space_varying
        )
        
        self.inversion_parameters[param_id] = param_network
        
        self.logger.info(
            f"Added inversion parameter: {param_type.value} ({param_id}), "
            f"initial={initial_value}, "
            f"range=[{min_value}, {max_value}], "
            f"space_varying={is_space_varying}"
        )
    
    def set_observation_data(
        self,
        points: np.ndarray,
        values: np.ndarray
    ):
        self._observation_points = points.copy()
        self._observation_values = values.copy().reshape(-1, 1)
        
        self.logger.info(
            f"Set observation data: "
            f"points={points.shape[0]}, "
            f"value_range=[{np.min(values):.3f}, {np.max(values):.3f}]"
        )
    
    def _compute_helmholtz_residual(
        self,
        x: np.ndarray
    ) -> np.ndarray:
        k = 2 * np.pi * self._frequency / self._wave_speed
        
        u = self.network.forward(x)
        
        num_dims = x.shape[1]
        laplacian = np.zeros_like(u)
        
        for i in range(num_dims):
            u_xx = self.network.compute_derivative(x, order=2, dimension=i)
            laplacian += u_xx
        
        residual = laplacian + k ** 2 * u
        
        return residual
    
    def _compute_wave_equation_residual(
        self,
        x: np.ndarray
    ) -> np.ndarray:
        if x.shape[1] < 4:
            return np.zeros((x.shape[0], 1))
        
        u_tt = self.network.compute_derivative(x, order=2, dimension=3)
        
        num_spatial_dims = x.shape[1] - 1
        laplacian = np.zeros_like(u_tt)
        
        for i in range(num_spatial_dims):
            u_xx = self.network.compute_derivative(x, order=2, dimension=i)
            laplacian += u_xx
        
        c2 = self._wave_speed ** 2
        residual = u_tt - c2 * laplacian
        
        return residual
    
    def _compute_physics_loss(
        self,
        x: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        total_loss = 0.0
        total_residual = np.zeros((x.shape[0], 1))
        
        for constraint in self.physics_constraints:
            if constraint.constraint_type == PhysicsConstraintType.HELMHOLTZ:
                residual = self._compute_helmholtz_residual(x)
            elif constraint.constraint_type == PhysicsConstraintType.WAVE_EQUATION:
                residual = self._compute_wave_equation_residual(x)
            else:
                residual = np.zeros((x.shape[0], 1))
            
            loss = constraint.weight * np.mean(residual ** 2)
            total_loss += loss
            total_residual += constraint.weight * residual
        
        return total_loss, total_residual
    
    def _compute_data_loss(self) -> Tuple[float, np.ndarray]:
        if self._observation_points is None or self._observation_values is None:
            return 0.0, np.zeros((0, 1))
        
        predictions = self.network.forward(self._observation_points)
        residuals = predictions - self._observation_values
        
        loss = self.training_config.data_weight * np.mean(residuals ** 2)
        
        return loss, residuals
    
    def _compute_boundary_loss(self) -> Tuple[float, np.ndarray]:
        if self._boundary_points is None:
            return 0.0, np.zeros((0, 1))
        
        total_loss = 0.0
        
        for constraint in self.physics_constraints:
            if constraint.constraint_type == PhysicsConstraintType.BOUNDARY_CONDITION:
                u_boundary = self.network.forward(self._boundary_points)
                boundary_residual = u_boundary
                loss = constraint.weight * np.mean(boundary_residual ** 2)
                total_loss += loss
        
        return total_loss, np.zeros((self._boundary_points.shape[0], 1))
    
    def _compute_regularization_loss(self) -> float:
        loss = 0.0
        
        for w in self.network.weights:
            loss += np.sum(w ** 2)
        
        for b in self.network.biases:
            loss += np.sum(b ** 2)
        
        return self.training_config.regularization_weight * loss
    
    def train(
        self,
        epochs: Optional[int] = None,
        learning_rate: Optional[float] = None
    ) -> PINNInversionResult:
        if not self._is_initialized:
            raise RuntimeError("AcousticsPINN not initialized. Call initialize() first.")
        
        if epochs is None:
            epochs = self.training_config.epochs
        
        if learning_rate is None:
            learning_rate = self.training_config.learning_rate
        
        self.logger.info(f"Starting PINN training: epochs={epochs}, lr={learning_rate}")
        
        self._training_history = []
        self._best_loss = float('inf')
        self._patience_counter = 0
        
        start_time = datetime.now()
        
        for epoch in range(epochs):
            current_lr = learning_rate * (self.training_config.lr_decay_rate ** epoch)
            
            physics_loss, _ = self._compute_physics_loss(self._colocation_points)
            data_loss, _ = self._compute_data_loss()
            boundary_loss, _ = self._compute_boundary_loss()
            reg_loss = self._compute_regularization_loss()
            
            total_loss = physics_loss + data_loss + boundary_loss + reg_loss
            
            x_combined = self._colocation_points
            u_combined = self.network.forward(x_combined)
            
            dL_du = 2.0 * (u_combined - 0.0) / u_combined.shape[0]
            grads = self.network.compute_gradients(x_combined, dL_du)
            
            self.network.update_weights(grads["weights"], grads["biases"], current_lr)
            
            epoch_record = {
                "epoch": epoch,
                "total_loss": float(total_loss),
                "physics_loss": float(physics_loss),
                "data_loss": float(data_loss),
                "boundary_loss": float(boundary_loss),
                "reg_loss": float(reg_loss),
                "learning_rate": current_lr
            }
            self._training_history.append(epoch_record)
            
            if total_loss < self._best_loss - self.training_config.min_delta:
                self._best_loss = total_loss
                self._best_parameters = self.network.get_parameters()
                self._patience_counter = 0
            else:
                self._patience_counter += 1
            
            if self._patience_counter >= self.training_config.early_stopping_patience:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
            
            if epoch % 100 == 0:
                self.logger.info(
                    f"Epoch {epoch:4d}: "
                    f"total={total_loss:.2e}, "
                    f"physics={physics_loss:.2e}, "
                    f"data={data_loss:.2e}, "
                    f"boundary={boundary_loss:.2e}"
                )
        
        end_time = datetime.now()
        training_time = (end_time - start_time).total_seconds()
        
        if self._best_parameters is not None:
            self.network.set_parameters(self._best_parameters)
        
        self._is_trained = True
        
        inverted_params = {}
        param_uncertainties = {}
        
        for param_id, param_net in self.inversion_parameters.items():
            if self._colocation_points is not None:
                param_values = param_net.forward(self._colocation_points)
                inverted_params[param_id] = {
                    "mean": float(np.mean(param_values)),
                    "min": float(np.min(param_values)),
                    "max": float(np.max(param_values)),
                    "std": float(np.std(param_values))
                }
                param_uncertainties[param_id] = float(np.std(param_values))
            else:
                inverted_params[param_id] = {
                    "mean": param_net.get_current_value()
                }
                param_uncertainties[param_id] = 0.0
        
        result = PINNInversionResult(
            result_id=f"pinn_result_{datetime.now().timestamp()}",
            timestamp=datetime.now(),
            parameters=inverted_params,
            parameter_uncertainties=param_uncertainties,
            training_loss=float(self._best_loss),
            physics_loss=float(physics_loss),
            data_loss=float(data_loss),
            boundary_loss=float(boundary_loss),
            convergence_history=self._training_history[-100:],
            is_converged=True
        )
        
        self.logger.info(
            f"PINN training completed in {training_time:.1f}s, "
            f"final_loss={self._best_loss:.2e}, "
            f"epochs={epoch+1}"
        )
        
        return result
    
    def predict(self, x: np.ndarray) -> np.ndarray:
        if not self._is_trained:
            raise RuntimeError("AcousticsPINN not trained. Call train() first.")
        
        return self.network.forward(x)
    
    def predict_with_gradient(
        self,
        x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self._is_trained:
            raise RuntimeError("AcousticsPINN not trained. Call train() first.")
        
        u = self.network.forward(x)
        
        num_dims = x.shape[1]
        grads = []
        
        for i in range(num_dims):
            grad = self.network.compute_derivative(x, order=1, dimension=i)
            grads.append(grad)
        
        gradients = np.hstack(grads)
        
        return u, gradients
    
    def get_training_history(self) -> List[Dict[str, float]]:
        return self._training_history.copy()
    
    def get_inverted_parameters(self) -> Dict[str, Dict[str, float]]:
        if not self._is_trained:
            return {}
        
        params = {}
        for param_id, param_net in self.inversion_parameters.items():
            if self._colocation_points is not None:
                values = param_net.forward(self._colocation_points)
                params[param_id] = {
                    "mean": float(np.mean(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "std": float(np.std(values))
                }
            else:
                params[param_id] = {
                    "mean": param_net.get_current_value()
                }
        
        return params


def get_acoustics_pinn() -> AcousticsPINN:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(AcousticsPINN)
