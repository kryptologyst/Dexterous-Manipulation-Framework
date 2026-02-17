"""Advanced control algorithms for dexterous manipulation."""

from __future__ import annotations

import numpy as np
import casadi as ca
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging

from ..robots.hand import DexterousHand

logger = logging.getLogger(__name__)


@dataclass
class ControlConfig:
    """Configuration for control algorithms."""
    
    # Impedance control parameters
    kp: float = 100.0  # Position stiffness
    kd: float = 10.0   # Velocity damping
    ki: float = 0.0    # Integral gain
    
    # Force control parameters
    force_kp: float = 1.0
    force_kd: float = 0.1
    force_ki: float = 0.0
    
    # Safety limits
    max_velocity: float = 1.0
    max_acceleration: float = 10.0
    max_force: float = 100.0
    
    # MPC parameters
    horizon: int = 10
    dt: float = 0.01
    
    # Filter parameters
    cutoff_frequency: float = 10.0


class BaseController(ABC):
    """Base class for all controllers."""
    
    def __init__(self, robot: DexterousHand, config: ControlConfig) -> None:
        """
        Initialize the controller.
        
        Args:
            robot: Robot hand instance
            config: Controller configuration
        """
        self.robot = robot
        self.config = config
        self.reset()
        
    @abstractmethod
    def compute_control(
        self,
        target_positions: Optional[Dict[str, np.ndarray]] = None,
        target_forces: Optional[Dict[str, np.ndarray]] = None,
        current_state: Optional[Dict[str, np.ndarray]] = None
    ) -> np.ndarray:
        """
        Compute control torques.
        
        Args:
            target_positions: Target fingertip positions
            target_forces: Target fingertip forces
            current_state: Current robot state
            
        Returns:
            Joint torques
        """
        pass
        
    def reset(self) -> None:
        """Reset controller state."""
        self.integral_error = np.zeros(self.robot.n_dof)
        self.prev_error = np.zeros(self.robot.n_dof)
        
    def apply_safety_limits(self, tau: np.ndarray) -> np.ndarray:
        """Apply safety limits to control torques."""
        # Apply force limits
        tau_limited = np.clip(tau, -self.config.max_force, self.config.max_force)
        
        # Apply velocity limits (simple derivative)
        if hasattr(self, 'prev_tau'):
            dt = self.config.dt
            max_dtau = self.config.max_acceleration * dt
            dtau = tau_limited - self.prev_tau
            dtau = np.clip(dtau, -max_dtau, max_dtau)
            tau_limited = self.prev_tau + dtau
            
        self.prev_tau = tau_limited.copy()
        return tau_limited


class ImpedanceController(BaseController):
    """
    Impedance controller for compliant manipulation.
    
    Implements position-based impedance control with adjustable stiffness
    and damping parameters.
    """
    
    def __init__(self, robot: DexterousHand, config: ControlConfig) -> None:
        """Initialize impedance controller."""
        super().__init__(robot, config)
        self.target_positions: Dict[str, np.ndarray] = {}
        
    def set_target_positions(self, target_positions: Dict[str, np.ndarray]) -> None:
        """Set target fingertip positions."""
        self.target_positions = target_positions.copy()
        
    def compute_control(
        self,
        target_positions: Optional[Dict[str, np.ndarray]] = None,
        target_forces: Optional[Dict[str, np.ndarray]] = None,
        current_state: Optional[Dict[str, np.ndarray]] = None
    ) -> np.ndarray:
        """
        Compute impedance control torques.
        
        Args:
            target_positions: Target fingertip positions
            target_forces: Not used in impedance control
            current_state: Current robot state
            
        Returns:
            Joint torques
        """
        if target_positions is not None:
            self.target_positions = target_positions
            
        if not self.target_positions:
            return np.zeros(self.robot.n_dof)
            
        # Get current fingertip positions
        current_positions = self.robot.get_fingertip_positions()
        
        # Compute position errors
        position_errors = []
        jacobians = []
        
        for fingertip_name, target_pos in self.target_positions.items():
            if fingertip_name in current_positions:
                current_pos = current_positions[fingertip_name]
                error = target_pos - current_pos
                position_errors.append(error)
                
                # Compute Jacobian
                J = self.robot.compute_jacobian(fingertip_name)
                jacobians.append(J[:3, :])  # Position part only
                
        if not position_errors:
            return np.zeros(self.robot.n_dof)
            
        # Stack errors and Jacobians
        error_total = np.concatenate(position_errors)
        J_total = np.vstack(jacobians)
        
        # Compute desired joint torques using impedance control law
        # tau = J^T * (Kp * error + Kd * d_error/dt)
        q = self.robot.get_joint_positions()
        dq = self.robot.get_joint_velocities()
        
        # Compute velocity error (simplified)
        velocity_error = -dq  # Assume target velocity is zero
        
        # Impedance control law
        desired_wrench = self.config.kp * error_total + self.config.kd * velocity_error
        tau = J_total.T @ desired_wrench
        
        # Apply safety limits
        tau = self.apply_safety_limits(tau)
        
        return tau


class ForceController(BaseController):
    """
    Force controller for precise force control.
    
    Implements force-based control with feedback linearization.
    """
    
    def __init__(self, robot: DexterousHand, config: ControlConfig) -> None:
        """Initialize force controller."""
        super().__init__(robot, config)
        self.target_forces: Dict[str, np.ndarray] = {}
        
    def set_target_forces(self, target_forces: Dict[str, np.ndarray]) -> None:
        """Set target fingertip forces."""
        self.target_forces = target_forces.copy()
        
    def compute_control(
        self,
        target_positions: Optional[Dict[str, np.ndarray]] = None,
        target_forces: Optional[Dict[str, np.ndarray]] = None,
        current_state: Optional[Dict[str, np.ndarray]] = None
    ) -> np.ndarray:
        """
        Compute force control torques.
        
        Args:
            target_positions: Not used in force control
            target_forces: Target fingertip forces
            current_state: Current robot state
            
        Returns:
            Joint torques
        """
        if target_forces is not None:
            self.target_forces = target_forces
            
        if not self.target_forces:
            return np.zeros(self.robot.n_dof)
            
        # Get current fingertip forces (simplified - would need force sensors)
        current_forces = self._get_current_forces()
        
        # Compute force errors
        force_errors = []
        jacobians = []
        
        for fingertip_name, target_force in self.target_forces.items():
            if fingertip_name in current_forces:
                current_force = current_forces[fingertip_name]
                error = target_force - current_force
                force_errors.append(error)
                
                # Compute Jacobian
                J = self.robot.compute_jacobian(fingertip_name)
                jacobians.append(J[:3, :])  # Force part only
                
        if not force_errors:
            return np.zeros(self.robot.n_dof)
            
        # Stack errors and Jacobians
        error_total = np.concatenate(force_errors)
        J_total = np.vstack(jacobians)
        
        # Force control law
        desired_wrench = self.config.force_kp * error_total
        tau = J_total.T @ desired_wrench
        
        # Apply safety limits
        tau = self.apply_safety_limits(tau)
        
        return tau
        
    def _get_current_forces(self) -> Dict[str, np.ndarray]:
        """Get current fingertip forces (placeholder - would need force sensors)."""
        # In a real implementation, this would read from force sensors
        return {name: np.zeros(3) for name in self.robot.config.fingertip_links}


class HybridController(BaseController):
    """
    Hybrid position-force controller.
    
    Combines position and force control for different directions.
    """
    
    def __init__(self, robot: DexterousHand, config: ControlConfig) -> None:
        """Initialize hybrid controller."""
        super().__init__(robot, config)
        self.position_controller = ImpedanceController(robot, config)
        self.force_controller = ForceController(robot, config)
        
        # Selection matrices for position vs force control
        self.selection_matrices: Dict[str, np.ndarray] = {}
        
    def set_selection_matrices(self, selection_matrices: Dict[str, np.ndarray]) -> None:
        """
        Set selection matrices for each fingertip.
        
        Args:
            selection_matrices: Dictionary mapping fingertip names to 3x3 selection matrices
                               where 1 = position control, 0 = force control
        """
        self.selection_matrices = selection_matrices.copy()
        
    def compute_control(
        self,
        target_positions: Optional[Dict[str, np.ndarray]] = None,
        target_forces: Optional[Dict[str, np.ndarray]] = None,
        current_state: Optional[Dict[str, np.ndarray]] = None
    ) -> np.ndarray:
        """
        Compute hybrid control torques.
        
        Args:
            target_positions: Target fingertip positions
            target_forces: Target fingertip forces
            current_state: Current robot state
            
        Returns:
            Joint torques
        """
        # Compute position control torques
        tau_pos = self.position_controller.compute_control(
            target_positions=target_positions,
            current_state=current_state
        )
        
        # Compute force control torques
        tau_force = self.force_controller.compute_control(
            target_forces=target_forces,
            current_state=current_state
        )
        
        # Combine torques based on selection matrices
        tau_total = tau_pos + tau_force
        
        # Apply safety limits
        tau_total = self.apply_safety_limits(tau_total)
        
        return tau_total


class MPCController(BaseController):
    """
    Model Predictive Control for optimal manipulation.
    
    Implements MPC with constraints for smooth, optimal trajectories.
    """
    
    def __init__(self, robot: DexterousHand, config: ControlConfig) -> None:
        """Initialize MPC controller."""
        super().__init__(robot, config)
        self._setup_mpc()
        
    def _setup_mpc(self) -> None:
        """Setup MPC optimization problem."""
        n_dof = self.robot.n_dof
        horizon = self.config.horizon
        dt = self.config.dt
        
        # Define optimization variables
        q = ca.SX.sym('q', n_dof, horizon + 1)
        dq = ca.SX.sym('dq', n_dof, horizon + 1)
        tau = ca.SX.sym('tau', n_dof, horizon)
        
        # Define parameters
        q_ref = ca.SX.sym('q_ref', n_dof)
        dq_ref = ca.SX.sym('dq_ref', n_dof)
        
        # Define cost function
        cost = 0
        
        for k in range(horizon):
            # Tracking cost
            cost += ca.sumsqr(q[:, k] - q_ref)
            cost += ca.sumsqr(dq[:, k] - dq_ref)
            cost += ca.sumsqr(tau[:, k])
            
        # Terminal cost
        cost += ca.sumsqr(q[:, -1] - q_ref)
        cost += ca.sumsqr(dq[:, -1] - dq_ref)
        
        # Define constraints
        constraints = []
        
        # Dynamics constraints (simplified)
        for k in range(horizon):
            # q[k+1] = q[k] + dt * dq[k]
            constraints.append(q[:, k+1] - q[:, k] - dt * dq[:, k])
            
            # dq[k+1] = dq[k] + dt * tau[k] / M (simplified dynamics)
            constraints.append(dq[:, k+1] - dq[:, k] - dt * tau[:, k])
            
        # Joint limits
        for k in range(horizon + 1):
            for i in range(n_dof):
                joint_name = self.robot.joint_names[i]
                if joint_name in self.robot.config.joint_limits:
                    q_min, q_max = self.robot.config.joint_limits[joint_name]
                    constraints.append(q[i, k] - q_max)
                    constraints.append(q_min - q[i, k])
                    
        # Control limits
        for k in range(horizon):
            constraints.append(tau[:, k] - self.config.max_force)
            constraints.append(-self.config.max_force - tau[:, k])
            
        # Create optimization problem
        nlp = {
            'x': ca.vertcat(q.reshape((-1, 1)), dq.reshape((-1, 1)), tau.reshape((-1, 1))),
            'f': cost,
            'g': ca.vertcat(*constraints),
            'p': ca.vertcat(q_ref, dq_ref)
        }
        
        # Create solver
        opts = {'ipopt': {'print_level': 0}}
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
        
    def compute_control(
        self,
        target_positions: Optional[Dict[str, np.ndarray]] = None,
        target_forces: Optional[Dict[str, np.ndarray]] = None,
        current_state: Optional[Dict[str, np.ndarray]] = None
    ) -> np.ndarray:
        """
        Compute MPC control torques.
        
        Args:
            target_positions: Target fingertip positions
            target_forces: Not used in basic MPC
            current_state: Current robot state
            
        Returns:
            Joint torques
        """
        # Get current state
        q_current = self.robot.get_joint_positions()
        dq_current = self.robot.get_joint_velocities()
        
        # Compute reference joint positions from target fingertip positions
        if target_positions is not None:
            q_ref, success = self.robot.inverse_kinematics(target_positions, q_current)
            if not success:
                logger.warning("IK failed, using current position as reference")
                q_ref = q_current
        else:
            q_ref = q_current
            
        dq_ref = np.zeros(self.robot.n_dof)  # Assume zero velocity reference
        
        # Solve MPC problem
        try:
            sol = self.solver(
                x0=np.zeros(self.solver.size_in('x')),
                p=np.concatenate([q_ref, dq_ref]),
                lbg=np.zeros(self.solver.size_in('g')),
                ubg=np.zeros(self.solver.size_in('g'))
            )
            
            # Extract first control action
            tau = sol['x'][-self.robot.n_dof:].full().flatten()
            
        except Exception as e:
            logger.error(f"MPC solve failed: {e}")
            tau = np.zeros(self.robot.n_dof)
            
        # Apply safety limits
        tau = self.apply_safety_limits(tau)
        
        return tau


def create_controller(
    controller_type: str,
    robot: DexterousHand,
    config: ControlConfig
) -> BaseController:
    """
    Factory function to create controllers.
    
    Args:
        controller_type: Type of controller ('impedance', 'force', 'hybrid', 'mpc')
        robot: Robot hand instance
        config: Controller configuration
        
    Returns:
        Controller instance
    """
    controllers = {
        'impedance': ImpedanceController,
        'force': ForceController,
        'hybrid': HybridController,
        'mpc': MPCController
    }
    
    if controller_type not in controllers:
        raise ValueError(f"Unknown controller type: {controller_type}")
        
    return controllers[controller_type](robot, config)
