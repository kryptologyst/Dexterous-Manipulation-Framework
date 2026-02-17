"""Tests for the dexterous manipulation framework."""

import pytest
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from robots.hand import DexterousHand, HandConfig
from control.controllers import ControlConfig, ImpedanceController
from simulation.simulator import SimConfig
from utils.evaluation import ManipulationMetrics, ManipulationEvaluator


class TestDexterousHand:
    """Test cases for DexterousHand class."""
    
    def test_hand_creation(self):
        """Test creating a robot hand."""
        config = HandConfig(
            name="test_hand",
            urdf_path="robots/urdf/simple_hand.urdf",
            fingertip_links=["thumb_tip", "index_tip"]
        )
        
        # This will fail if URDF doesn't exist, but we can test the config
        assert config.name == "test_hand"
        assert config.urdf_path == "robots/urdf/simple_hand.urdf"
        assert len(config.fingertip_links) == 2
        
    def test_hand_config_defaults(self):
        """Test HandConfig default values."""
        config = HandConfig(name="test", urdf_path="test.urdf")
        
        assert config.base_link == "base_link"
        assert config.fingertip_links == []
        assert config.joint_limits == {}
        assert config.max_velocities == {}
        assert config.max_forces == {}


class TestControlConfig:
    """Test cases for ControlConfig class."""
    
    def test_control_config_defaults(self):
        """Test ControlConfig default values."""
        config = ControlConfig()
        
        assert config.kp == 100.0
        assert config.kd == 10.0
        assert config.ki == 0.0
        assert config.max_velocity == 1.0
        assert config.max_acceleration == 10.0
        assert config.max_force == 100.0
        
    def test_control_config_custom(self):
        """Test ControlConfig with custom values."""
        config = ControlConfig(
            kp=200.0,
            kd=20.0,
            max_force=150.0
        )
        
        assert config.kp == 200.0
        assert config.kd == 20.0
        assert config.max_force == 150.0


class TestSimConfig:
    """Test cases for SimConfig class."""
    
    def test_sim_config_defaults(self):
        """Test SimConfig default values."""
        config = SimConfig()
        
        assert config.timestep == 0.001
        assert config.gravity == (0, 0, -9.81)
        assert config.enable_gui is True
        assert config.width == 1280
        assert config.height == 720
        
    def test_sim_config_custom(self):
        """Test SimConfig with custom values."""
        config = SimConfig(
            timestep=0.01,
            enable_gui=False,
            width=1920,
            height=1080
        )
        
        assert config.timestep == 0.01
        assert config.enable_gui is False
        assert config.width == 1920
        assert config.height == 1080


class TestManipulationMetrics:
    """Test cases for ManipulationMetrics class."""
    
    def test_metrics_defaults(self):
        """Test ManipulationMetrics default values."""
        metrics = ManipulationMetrics()
        
        assert metrics.grasp_success_rate == 0.0
        assert metrics.position_rmse == 0.0
        assert metrics.execution_time == 0.0
        assert metrics.collision_count == 0
        
    def test_metrics_to_dict(self):
        """Test converting metrics to dictionary."""
        metrics = ManipulationMetrics(
            grasp_success_rate=0.8,
            position_rmse=0.01,
            execution_time=5.0
        )
        
        metrics_dict = metrics.to_dict()
        
        assert metrics_dict['grasp_success_rate'] == 0.8
        assert metrics_dict['position_rmse'] == 0.01
        assert metrics_dict['execution_time'] == 5.0


class TestManipulationEvaluator:
    """Test cases for ManipulationEvaluator class."""
    
    def test_evaluator_creation(self):
        """Test creating an evaluator."""
        evaluator = ManipulationEvaluator("test_results")
        
        assert evaluator.results_dir.name == "test_results"
        assert len(evaluator.results) == 0
        
    def test_evaluator_empty_trajectory(self):
        """Test evaluation with empty trajectory."""
        evaluator = ManipulationEvaluator("test_results")
        
        metrics = evaluator.evaluate_trajectory(
            trajectory_data=[],
            target_positions={"thumb_tip": np.array([0, 0, 0])}
        )
        
        assert isinstance(metrics, ManipulationMetrics)
        assert metrics.grasp_success_rate == 0.0
        
    def test_evaluator_simple_trajectory(self):
        """Test evaluation with simple trajectory."""
        evaluator = ManipulationEvaluator("test_results")
        
        # Create simple trajectory data
        trajectory_data = [
            {
                'time': 0.0,
                'joint_positions': np.array([0, 0, 0]),
                'fingertip_positions': {'thumb_tip': np.array([0, 0, 0])}
            },
            {
                'time': 1.0,
                'joint_positions': np.array([0.1, 0.1, 0.1]),
                'fingertip_positions': {'thumb_tip': np.array([0.01, 0.01, 0.01])}
            }
        ]
        
        target_positions = {'thumb_tip': np.array([0.01, 0.01, 0.01])}
        
        metrics = evaluator.evaluate_trajectory(
            trajectory_data=trajectory_data,
            target_positions=target_positions
        )
        
        assert isinstance(metrics, ManipulationMetrics)
        assert metrics.execution_time == 1.0


class TestUtilityFunctions:
    """Test utility functions."""
    
    def test_numpy_array_operations(self):
        """Test basic numpy operations used in the framework."""
        # Test array creation
        arr = np.array([1, 2, 3])
        assert len(arr) == 3
        
        # Test array operations
        arr2 = arr * 2
        assert np.array_equal(arr2, np.array([2, 4, 6]))
        
        # Test norm calculation
        norm = np.linalg.norm(arr)
        assert abs(norm - np.sqrt(14)) < 1e-10
        
    def test_path_operations(self):
        """Test path operations."""
        path = Path("test/path")
        assert path.name == "path"
        assert path.parent.name == "test"


if __name__ == "__main__":
    pytest.main([__file__])
