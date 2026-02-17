"""Evaluation metrics and benchmarking for dexterous manipulation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass, field
from pathlib import Path
import logging
import json
import time

logger = logging.getLogger(__name__)


@dataclass
class ManipulationMetrics:
    """Metrics for manipulation performance evaluation."""
    
    # Success metrics
    grasp_success_rate: float = 0.0
    task_completion_rate: float = 0.0
    
    # Accuracy metrics
    position_rmse: float = 0.0
    orientation_rmse: float = 0.0
    force_rmse: float = 0.0
    
    # Smoothness metrics
    jerk_norm: float = 0.0
    acceleration_norm: float = 0.0
    
    # Efficiency metrics
    energy_consumption: float = 0.0
    execution_time: float = 0.0
    
    # Stability metrics
    overshoot: float = 0.0
    settling_time: float = 0.0
    
    # Additional metrics
    collision_count: int = 0
    self_collision_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            'grasp_success_rate': self.grasp_success_rate,
            'task_completion_rate': self.task_completion_rate,
            'position_rmse': self.position_rmse,
            'orientation_rmse': self.orientation_rmse,
            'force_rmse': self.force_rmse,
            'jerk_norm': self.jerk_norm,
            'acceleration_norm': self.acceleration_norm,
            'energy_consumption': self.energy_consumption,
            'execution_time': self.execution_time,
            'overshoot': self.overshoot,
            'settling_time': self.settling_time,
            'collision_count': self.collision_count,
            'self_collision_count': self.self_collision_count
        }


@dataclass
class EvaluationResult:
    """Results from a single evaluation run."""
    
    task_name: str
    controller_type: str
    robot_config: str
    metrics: ManipulationMetrics
    trajectory_data: List[Dict[str, Any]] = field(default_factory=list)
    execution_log: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return {
            'task_name': self.task_name,
            'controller_type': self.controller_type,
            'robot_config': self.robot_config,
            'metrics': self.metrics.to_dict(),
            'trajectory_data': self.trajectory_data,
            'execution_log': self.execution_log,
            'timestamp': self.timestamp
        }


class ManipulationEvaluator:
    """
    Comprehensive evaluator for dexterous manipulation performance.
    
    Provides standardized metrics and benchmarking capabilities
    for comparing different controllers and robot configurations.
    """
    
    def __init__(self, results_dir: str = "results") -> None:
        """
        Initialize the evaluator.
        
        Args:
            results_dir: Directory to save evaluation results
        """
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        
        self.results: List[EvaluationResult] = []
        
    def evaluate_trajectory(
        self,
        trajectory_data: List[Dict[str, Any]],
        target_positions: Dict[str, np.ndarray],
        target_forces: Optional[Dict[str, np.ndarray]] = None,
        task_name: str = "manipulation_task"
    ) -> ManipulationMetrics:
        """
        Evaluate manipulation performance from trajectory data.
        
        Args:
            trajectory_data: List of trajectory points with joint positions and fingertip positions
            target_positions: Target fingertip positions
            target_forces: Target fingertip forces (optional)
            task_name: Name of the task
            
        Returns:
            ManipulationMetrics object
        """
        if not trajectory_data:
            return ManipulationMetrics()
            
        # Extract data
        times = [point['time'] for point in trajectory_data]
        joint_positions = [point['joint_positions'] for point in trajectory_data]
        fingertip_positions = [point['fingertip_positions'] for point in trajectory_data]
        
        # Convert to numpy arrays
        times = np.array(times)
        joint_positions = np.array(joint_positions)
        
        # Compute metrics
        metrics = ManipulationMetrics()
        
        # Success metrics
        metrics.grasp_success_rate = self._compute_grasp_success_rate(
            fingertip_positions, target_positions
        )
        metrics.task_completion_rate = self._compute_task_completion_rate(
            fingertip_positions, target_positions
        )
        
        # Accuracy metrics
        metrics.position_rmse = self._compute_position_rmse(
            fingertip_positions, target_positions
        )
        metrics.orientation_rmse = self._compute_orientation_rmse(
            fingertip_positions, target_positions
        )
        
        if target_forces is not None:
            metrics.force_rmse = self._compute_force_rmse(
                trajectory_data, target_forces
            )
            
        # Smoothness metrics
        metrics.jerk_norm = self._compute_jerk_norm(joint_positions, times)
        metrics.acceleration_norm = self._compute_acceleration_norm(joint_positions, times)
        
        # Efficiency metrics
        metrics.energy_consumption = self._compute_energy_consumption(trajectory_data)
        metrics.execution_time = times[-1] - times[0] if len(times) > 1 else 0.0
        
        # Stability metrics
        metrics.overshoot = self._compute_overshoot(fingertip_positions, target_positions)
        metrics.settling_time = self._compute_settling_time(
            fingertip_positions, target_positions, times
        )
        
        return metrics
        
    def _compute_grasp_success_rate(
        self,
        fingertip_positions: List[Dict[str, np.ndarray]],
        target_positions: Dict[str, np.ndarray]
    ) -> float:
        """Compute grasp success rate based on final positions."""
        if not fingertip_positions:
            return 0.0
            
        final_positions = fingertip_positions[-1]
        success_count = 0
        total_count = 0
        
        for fingertip_name, target_pos in target_positions.items():
            if fingertip_name in final_positions:
                current_pos = final_positions[fingertip_name]
                error = np.linalg.norm(target_pos - current_pos)
                if error < 0.01:  # 1cm threshold
                    success_count += 1
                total_count += 1
                
        return success_count / total_count if total_count > 0 else 0.0
        
    def _compute_task_completion_rate(
        self,
        fingertip_positions: List[Dict[str, np.ndarray]],
        target_positions: Dict[str, np.ndarray]
    ) -> float:
        """Compute task completion rate based on trajectory progress."""
        if not fingertip_positions:
            return 0.0
            
        completion_rates = []
        
        for fingertip_name, target_pos in target_positions.items():
            if fingertip_name not in fingertip_positions[0]:
                continue
                
            initial_pos = fingertip_positions[0][fingertip_name]
            final_pos = fingertip_positions[-1][fingertip_name]
            
            total_distance = np.linalg.norm(target_pos - initial_pos)
            achieved_distance = np.linalg.norm(final_pos - initial_pos)
            
            if total_distance > 1e-6:
                completion_rate = min(achieved_distance / total_distance, 1.0)
                completion_rates.append(completion_rate)
                
        return np.mean(completion_rates) if completion_rates else 0.0
        
    def _compute_position_rmse(
        self,
        fingertip_positions: List[Dict[str, np.ndarray]],
        target_positions: Dict[str, np.ndarray]
    ) -> float:
        """Compute root mean square error for fingertip positions."""
        errors = []
        
        for fingertip_name, target_pos in target_positions.items():
            for positions in fingertip_positions:
                if fingertip_name in positions:
                    current_pos = positions[fingertip_name]
                    error = np.linalg.norm(target_pos - current_pos)
                    errors.append(error)
                    
        return np.sqrt(np.mean(np.square(errors))) if errors else 0.0
        
    def _compute_orientation_rmse(
        self,
        fingertip_positions: List[Dict[str, np.ndarray]],
        target_positions: Dict[str, np.ndarray]
    ) -> float:
        """Compute root mean square error for fingertip orientations."""
        # Simplified orientation error computation
        # In a full implementation, this would use proper rotation matrices
        return 0.0
        
    def _compute_force_rmse(
        self,
        trajectory_data: List[Dict[str, Any]],
        target_forces: Dict[str, np.ndarray]
    ) -> float:
        """Compute root mean square error for fingertip forces."""
        # Placeholder for force error computation
        # Would require force sensor data in trajectory
        return 0.0
        
    def _compute_jerk_norm(self, joint_positions: np.ndarray, times: np.ndarray) -> float:
        """Compute jerk norm for smoothness evaluation."""
        if len(joint_positions) < 3:
            return 0.0
            
        # Compute first derivative (velocity)
        dt = np.diff(times)
        velocities = np.diff(joint_positions, axis=0) / dt[:, np.newaxis]
        
        # Compute second derivative (acceleration)
        dt_acc = dt[:-1]
        accelerations = np.diff(velocities, axis=0) / dt_acc[:, np.newaxis]
        
        # Compute third derivative (jerk)
        if len(accelerations) < 2:
            return 0.0
            
        dt_jerk = dt_acc[:-1]
        jerks = np.diff(accelerations, axis=0) / dt_jerk[:, np.newaxis]
        
        # Compute jerk norm
        jerk_norms = np.linalg.norm(jerks, axis=1)
        return np.mean(jerk_norms)
        
    def _compute_acceleration_norm(self, joint_positions: np.ndarray, times: np.ndarray) -> float:
        """Compute acceleration norm for smoothness evaluation."""
        if len(joint_positions) < 2:
            return 0.0
            
        # Compute first derivative (velocity)
        dt = np.diff(times)
        velocities = np.diff(joint_positions, axis=0) / dt[:, np.newaxis]
        
        # Compute second derivative (acceleration)
        dt_acc = dt[:-1]
        accelerations = np.diff(velocities, axis=0) / dt_acc[:, np.newaxis]
        
        # Compute acceleration norm
        acc_norms = np.linalg.norm(accelerations, axis=1)
        return np.mean(acc_norms)
        
    def _compute_energy_consumption(self, trajectory_data: List[Dict[str, Any]]) -> float:
        """Compute energy consumption from trajectory data."""
        # Placeholder for energy computation
        # Would require torque data and integration
        return 0.0
        
    def _compute_overshoot(
        self,
        fingertip_positions: List[Dict[str, np.ndarray]],
        target_positions: Dict[str, np.ndarray]
    ) -> float:
        """Compute overshoot percentage."""
        overshoots = []
        
        for fingertip_name, target_pos in target_positions.items():
            if fingertip_name not in fingertip_positions[0]:
                continue
                
            initial_pos = fingertip_positions[0][fingertip_name]
            total_distance = np.linalg.norm(target_pos - initial_pos)
            
            if total_distance < 1e-6:
                continue
                
            max_distance = 0.0
            for positions in fingertip_positions:
                if fingertip_name in positions:
                    current_pos = positions[fingertip_name]
                    distance = np.linalg.norm(current_pos - initial_pos)
                    max_distance = max(max_distance, distance)
                    
            if max_distance > total_distance:
                overshoot = (max_distance - total_distance) / total_distance
                overshoots.append(overshoot)
                
        return np.mean(overshoots) if overshoots else 0.0
        
    def _compute_settling_time(
        self,
        fingertip_positions: List[Dict[str, np.ndarray]],
        target_positions: Dict[str, np.ndarray],
        times: np.ndarray
    ) -> float:
        """Compute settling time (time to reach 2% of final value)."""
        if len(fingertip_positions) < 2:
            return 0.0
            
        settling_times = []
        
        for fingertip_name, target_pos in target_positions.items():
            if fingertip_name not in fingertip_positions[0]:
                continue
                
            initial_pos = fingertip_positions[0][fingertip_name]
            final_pos = fingertip_positions[-1][fingertip_name]
            
            total_distance = np.linalg.norm(target_pos - initial_pos)
            threshold = 0.02 * total_distance
            
            if total_distance < 1e-6:
                continue
                
            # Find settling time
            for i, positions in enumerate(fingertip_positions):
                if fingertip_name in positions:
                    current_pos = positions[fingertip_name]
                    error = np.linalg.norm(target_pos - current_pos)
                    
                    if error < threshold:
                        settling_times.append(times[i])
                        break
                        
        return np.mean(settling_times) if settling_times else times[-1]
        
    def add_result(self, result: EvaluationResult) -> None:
        """Add an evaluation result."""
        self.results.append(result)
        
    def save_results(self, filename: Optional[str] = None) -> None:
        """Save evaluation results to file."""
        if filename is None:
            timestamp = int(time.time())
            filename = f"evaluation_results_{timestamp}.json"
            
        filepath = self.results_dir / filename
        
        # Convert results to dictionary format
        results_data = {
            'results': [result.to_dict() for result in self.results],
            'summary': self.get_summary()
        }
        
        with open(filepath, 'w') as f:
            json.dump(results_data, f, indent=2)
            
        logger.info(f"Results saved to {filepath}")
        
    def load_results(self, filename: str) -> None:
        """Load evaluation results from file."""
        filepath = self.results_dir / filename
        
        with open(filepath, 'r') as f:
            results_data = json.load(f)
            
        # Convert back to EvaluationResult objects
        self.results = []
        for result_dict in results_data['results']:
            metrics_dict = result_dict['metrics']
            metrics = ManipulationMetrics(**metrics_dict)
            
            result = EvaluationResult(
                task_name=result_dict['task_name'],
                controller_type=result_dict['controller_type'],
                robot_config=result_dict['robot_config'],
                metrics=metrics,
                trajectory_data=result_dict['trajectory_data'],
                execution_log=result_dict['execution_log'],
                timestamp=result_dict['timestamp']
            )
            self.results.append(result)
            
        logger.info(f"Results loaded from {filepath}")
        
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics of all results."""
        if not self.results:
            return {}
            
        # Group by controller type
        controller_groups = {}
        for result in self.results:
            if result.controller_type not in controller_groups:
                controller_groups[result.controller_type] = []
            controller_groups[result.controller_type].append(result)
            
        summary = {}
        for controller_type, results in controller_groups.items():
            metrics_list = [result.metrics for result in results]
            
            summary[controller_type] = {
                'count': len(results),
                'avg_grasp_success_rate': np.mean([m.grasp_success_rate for m in metrics_list]),
                'avg_position_rmse': np.mean([m.position_rmse for m in metrics_list]),
                'avg_execution_time': np.mean([m.execution_time for m in metrics_list]),
                'avg_energy_consumption': np.mean([m.energy_consumption for m in metrics_list]),
                'avg_jerk_norm': np.mean([m.jerk_norm for m in metrics_list])
            }
            
        return summary
        
    def create_leaderboard(self) -> pd.DataFrame:
        """Create a leaderboard DataFrame of results."""
        if not self.results:
            return pd.DataFrame()
            
        # Prepare data for DataFrame
        data = []
        for result in self.results:
            row = {
                'Task': result.task_name,
                'Controller': result.controller_type,
                'Robot': result.robot_config,
                'Grasp Success Rate': result.metrics.grasp_success_rate,
                'Position RMSE': result.metrics.position_rmse,
                'Execution Time': result.metrics.execution_time,
                'Energy Consumption': result.metrics.energy_consumption,
                'Jerk Norm': result.metrics.jerk_norm,
                'Timestamp': result.timestamp
            }
            data.append(row)
            
        df = pd.DataFrame(data)
        
        # Sort by grasp success rate (descending) and position RMSE (ascending)
        df = df.sort_values(['Grasp Success Rate', 'Position RMSE'], ascending=[False, True])
        
        return df
        
    def plot_metrics(self, save_path: Optional[str] = None) -> None:
        """Plot evaluation metrics."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            if not self.results:
                logger.warning("No results to plot")
                return
                
            # Create figure with subplots
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # Extract data
            controller_types = [r.controller_type for r in self.results]
            grasp_rates = [r.metrics.grasp_success_rate for r in self.results]
            position_rmse = [r.metrics.position_rmse for r in self.results]
            execution_times = [r.metrics.execution_time for r in self.results]
            jerk_norms = [r.metrics.jerk_norm for r in self.results]
            
            # Plot grasp success rates
            sns.boxplot(data={'Controller': controller_types, 'Grasp Success Rate': grasp_rates},
                       x='Controller', y='Grasp Success Rate', ax=axes[0, 0])
            axes[0, 0].set_title('Grasp Success Rate by Controller')
            
            # Plot position RMSE
            sns.boxplot(data={'Controller': controller_types, 'Position RMSE': position_rmse},
                       x='Controller', y='Position RMSE', ax=axes[0, 1])
            axes[0, 1].set_title('Position RMSE by Controller')
            
            # Plot execution times
            sns.boxplot(data={'Controller': controller_types, 'Execution Time': execution_times},
                       x='Controller', y='Execution Time', ax=axes[1, 0])
            axes[1, 0].set_title('Execution Time by Controller')
            
            # Plot jerk norms
            sns.boxplot(data={'Controller': controller_types, 'Jerk Norm': jerk_norms},
                       x='Controller', y='Jerk Norm', ax=axes[1, 1])
            axes[1, 1].set_title('Jerk Norm by Controller')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plot saved to {save_path}")
            else:
                plt.show()
                
        except ImportError:
            logger.warning("Matplotlib/Seaborn not available for plotting")
            
    def __repr__(self) -> str:
        """String representation of the evaluator."""
        return f"ManipulationEvaluator(results={len(self.results)})"
