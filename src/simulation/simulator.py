"""Physics simulation environment for dexterous manipulation."""

from __future__ import annotations

import numpy as np
import pybullet as p
import pybullet_data
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass
from pathlib import Path
import logging
import time

from ..robots.hand import DexterousHand
from ..control.controllers import BaseController

logger = logging.getLogger(__name__)


@dataclass
class SimConfig:
    """Configuration for simulation environment."""
    
    # Physics parameters
    timestep: float = 0.001
    gravity: Tuple[float, float, float] = (0, 0, -9.81)
    
    # Rendering parameters
    enable_gui: bool = True
    width: int = 1280
    height: int = 720
    
    # Contact parameters
    contact_stiffness: float = 1000.0
    contact_damping: float = 100.0
    
    # Safety parameters
    max_simulation_time: float = 60.0
    emergency_stop_threshold: float = 1000.0  # Force threshold for emergency stop


class PyBulletSimulator:
    """
    PyBullet-based physics simulation environment for dexterous manipulation.
    
    Provides realistic physics simulation with contact dynamics,
    collision detection, and real-time visualization.
    """
    
    def __init__(self, config: SimConfig) -> None:
        """
        Initialize the simulation environment.
        
        Args:
            config: Simulation configuration
        """
        self.config = config
        self.physics_client: Optional[int] = None
        self.robots: Dict[str, DexterousHand] = {}
        self.objects: Dict[str, int] = {}
        self.controllers: Dict[str, BaseController] = {}
        
        # Simulation state
        self.is_running = False
        self.simulation_time = 0.0
        self.step_count = 0
        
        # Performance monitoring
        self.last_step_time = 0.0
        self.step_times: List[float] = []
        
        # Initialize simulation
        self._setup_simulation()
        
    def _setup_simulation(self) -> None:
        """Setup PyBullet simulation environment."""
        try:
            # Connect to PyBullet
            if self.config.enable_gui:
                self.physics_client = p.connect(p.GUI)
                p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
                p.configureDebugVisualizer(p.COV_ENABLE_TINY_RENDERER, 0)
            else:
                self.physics_client = p.connect(p.DIRECT)
                
            # Set additional search path
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            
            # Configure physics
            p.setGravity(*self.config.gravity)
            p.setTimeStep(self.config.timestep)
            
            # Configure contact parameters
            p.setPhysicsEngineParameter(
                contactERP=0.9,
                contactCFM=0.0,
                numSolverIterations=100,
                numSubSteps=1
            )
            
            # Load ground plane
            self.ground_id = p.loadURDF("plane.urdf")
            
            logger.info("PyBullet simulation environment initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize simulation: {e}")
            raise
            
    def add_robot(self, robot: DexterousHand, name: str = "robot") -> None:
        """
        Add a robot to the simulation.
        
        Args:
            robot: Robot hand instance
            name: Name identifier for the robot
        """
        try:
            # Load robot URDF
            robot_id = p.loadURDF(
                robot.config.urdf_path,
                basePosition=[0, 0, 0],
                baseOrientation=[0, 0, 0, 1],
                useFixedBase=True
            )
            
            # Store robot information
            self.robots[name] = robot
            robot.simulation_id = robot_id
            
            # Get joint information
            num_joints = p.getNumJoints(robot_id)
            robot.joint_indices = []
            robot.joint_names = []
            
            for i in range(num_joints):
                joint_info = p.getJointInfo(robot_id, i)
                if joint_info[2] == p.JOINT_REVOLUTE or joint_info[2] == p.JOINT_PRISMATIC:
                    robot.joint_indices.append(i)
                    robot.joint_names.append(joint_info[1].decode('utf-8'))
                    
            logger.info(f"Added robot '{name}' with {len(robot.joint_indices)} joints")
            
        except Exception as e:
            logger.error(f"Failed to add robot '{name}': {e}")
            raise
            
    def add_object(
        self,
        urdf_path: str,
        position: Tuple[float, float, float] = (0, 0, 0),
        orientation: Tuple[float, float, float, float] = (0, 0, 0, 1),
        name: Optional[str] = None
    ) -> int:
        """
        Add an object to the simulation.
        
        Args:
            urdf_path: Path to object URDF file
            position: Initial position (x, y, z)
            orientation: Initial orientation (quaternion)
            name: Object name identifier
            
        Returns:
            Object ID in simulation
        """
        try:
            object_id = p.loadURDF(
                urdf_path,
                basePosition=position,
                baseOrientation=orientation
            )
            
            if name is None:
                name = f"object_{len(self.objects)}"
                
            self.objects[name] = object_id
            
            logger.info(f"Added object '{name}' at position {position}")
            return object_id
            
        except Exception as e:
            logger.error(f"Failed to add object: {e}")
            raise
            
    def add_controller(self, controller: BaseController, robot_name: str) -> None:
        """
        Add a controller for a robot.
        
        Args:
            controller: Controller instance
            robot_name: Name of the robot to control
        """
        if robot_name not in self.robots:
            raise ValueError(f"Robot '{robot_name}' not found")
            
        self.controllers[robot_name] = controller
        logger.info(f"Added controller for robot '{robot_name}'")
        
    def set_robot_state(self, robot_name: str, q: np.ndarray, dq: Optional[np.ndarray] = None) -> None:
        """
        Set robot joint positions and velocities.
        
        Args:
            robot_name: Name of the robot
            q: Joint positions
            dq: Joint velocities (optional)
        """
        if robot_name not in self.robots:
            raise ValueError(f"Robot '{robot_name}' not found")
            
        robot = self.robots[robot_name]
        
        # Set joint positions
        for i, joint_idx in enumerate(robot.joint_indices):
            p.resetJointState(robot.simulation_id, joint_idx, q[i])
            
        # Set joint velocities if provided
        if dq is not None:
            for i, joint_idx in enumerate(robot.joint_indices):
                p.resetJointState(robot.simulation_id, joint_idx, q[i], dq[i])
                
        # Update robot state
        robot.set_joint_positions(q)
        if dq is not None:
            robot.set_joint_velocities(dq)
            
    def get_robot_state(self, robot_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get robot joint positions and velocities.
        
        Args:
            robot_name: Name of the robot
            
        Returns:
            Tuple of (joint positions, joint velocities)
        """
        if robot_name not in self.robots:
            raise ValueError(f"Robot '{robot_name}' not found")
            
        robot = self.robots[robot_name]
        
        q = np.zeros(len(robot.joint_indices))
        dq = np.zeros(len(robot.joint_indices))
        
        for i, joint_idx in enumerate(robot.joint_indices):
            joint_state = p.getJointState(robot.simulation_id, joint_idx)
            q[i] = joint_state[0]
            dq[i] = joint_state[1]
            
        return q, dq
        
    def get_object_pose(self, object_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get object position and orientation.
        
        Args:
            object_name: Name of the object
            
        Returns:
            Tuple of (position, orientation quaternion)
        """
        if object_name not in self.objects:
            raise ValueError(f"Object '{object_name}' not found")
            
        object_id = self.objects[object_name]
        pose = p.getBasePositionAndOrientation(object_id)
        
        return np.array(pose[0]), np.array(pose[1])
        
    def get_contact_forces(self, robot_name: str) -> Dict[str, np.ndarray]:
        """
        Get contact forces for robot fingertips.
        
        Args:
            robot_name: Name of the robot
            
        Returns:
            Dictionary mapping fingertip names to contact forces
        """
        if robot_name not in self.robots:
            raise ValueError(f"Robot '{robot_name}' not found")
            
        robot = self.robots[robot_name]
        contact_forces = {}
        
        for fingertip_name in robot.config.fingertip_links:
            # Get contact points for fingertip
            fingertip_id = robot.model.getFrameId(fingertip_name)
            fingertip_pose = robot.data.oMf[fingertip_id]
            fingertip_pos = fingertip_pose.translation
            
            # Get contact forces (simplified - would need proper contact detection)
            contact_forces[fingertip_name] = np.zeros(3)
            
        return contact_forces
        
    def step(self) -> None:
        """Perform one simulation step."""
        if not self.is_running:
            return
            
        start_time = time.time()
        
        # Update robot states from simulation
        for robot_name, robot in self.robots.items():
            q, dq = self.get_robot_state(robot_name)
            robot.set_joint_positions(q)
            robot.set_joint_velocities(dq)
            
        # Compute control torques
        for robot_name, controller in self.controllers.items():
            if robot_name in self.robots:
                robot = self.robots[robot_name]
                
                # Get current state
                current_state = {
                    'q': robot.get_joint_positions(),
                    'dq': robot.get_joint_velocities(),
                    'tau': robot.get_joint_torques()
                }
                
                # Compute control torques
                tau = controller.compute_control(current_state=current_state)
                
                # Apply torques to simulation
                for i, joint_idx in enumerate(robot.joint_indices):
                    p.setJointMotorControl2(
                        robot.simulation_id,
                        joint_idx,
                        p.TORQUE_CONTROL,
                        force=tau[i]
                    )
                    
        # Step simulation
        p.stepSimulation()
        
        # Update simulation state
        self.simulation_time += self.config.timestep
        self.step_count += 1
        
        # Performance monitoring
        step_time = time.time() - start_time
        self.step_times.append(step_time)
        if len(self.step_times) > 1000:
            self.step_times.pop(0)
            
        # Safety checks
        self._check_safety_limits()
        
        # Check simulation time limit
        if self.simulation_time > self.config.max_simulation_time:
            logger.warning("Simulation time limit reached")
            self.stop()
            
    def _check_safety_limits(self) -> None:
        """Check safety limits and emergency stop conditions."""
        for robot_name, robot in self.robots.items():
            # Check joint torques
            tau = robot.get_joint_torques()
            max_torque = np.max(np.abs(tau))
            
            if max_torque > self.config.emergency_stop_threshold:
                logger.error(f"Emergency stop triggered for robot '{robot_name}': torque {max_torque}")
                self.stop()
                break
                
    def run_manipulation_task(
        self,
        target_positions: Dict[str, np.ndarray],
        duration: float = 5.0,
        robot_name: str = "robot"
    ) -> Dict[str, Any]:
        """
        Run a manipulation task with target fingertip positions.
        
        Args:
            target_positions: Target fingertip positions
            duration: Task duration in seconds
            robot_name: Name of the robot to control
            
        Returns:
            Task execution results
        """
        if robot_name not in self.robots:
            raise ValueError(f"Robot '{robot_name}' not found")
            
        if robot_name not in self.controllers:
            raise ValueError(f"No controller found for robot '{robot_name}'")
            
        robot = self.robots[robot_name]
        controller = self.controllers[robot_name]
        
        # Set target positions
        if hasattr(controller, 'set_target_positions'):
            controller.set_target_positions(target_positions)
            
        # Record initial state
        initial_q = robot.get_joint_positions()
        initial_positions = robot.get_fingertip_positions()
        
        # Run simulation
        self.start()
        
        start_time = time.time()
        trajectory_data = []
        
        while self.is_running and (time.time() - start_time) < duration:
            # Record trajectory data
            current_q = robot.get_joint_positions()
            current_positions = robot.get_fingertip_positions()
            
            trajectory_data.append({
                'time': self.simulation_time,
                'joint_positions': current_q.copy(),
                'fingertip_positions': {k: v.copy() for k, v in current_positions.items()}
            })
            
            self.step()
            
        self.stop()
        
        # Compute final results
        final_q = robot.get_joint_positions()
        final_positions = robot.get_fingertip_positions()
        
        # Compute tracking errors
        tracking_errors = {}
        for fingertip_name, target_pos in target_positions.items():
            if fingertip_name in final_positions:
                error = np.linalg.norm(target_pos - final_positions[fingertip_name])
                tracking_errors[fingertip_name] = error
                
        results = {
            'success': all(error < 0.01 for error in tracking_errors.values()),
            'tracking_errors': tracking_errors,
            'initial_positions': initial_positions,
            'final_positions': final_positions,
            'trajectory_data': trajectory_data,
            'simulation_time': self.simulation_time,
            'average_step_time': np.mean(self.step_times) if self.step_times else 0.0
        }
        
        return results
        
    def start(self) -> None:
        """Start the simulation."""
        self.is_running = True
        logger.info("Simulation started")
        
    def stop(self) -> None:
        """Stop the simulation."""
        self.is_running = False
        logger.info("Simulation stopped")
        
    def reset(self) -> None:
        """Reset the simulation to initial state."""
        self.stop()
        
        # Reset simulation time
        self.simulation_time = 0.0
        self.step_count = 0
        
        # Reset robots
        for robot_name, robot in self.robots.items():
            robot.reset()
            
        # Reset controllers
        for controller in self.controllers.values():
            controller.reset()
            
        logger.info("Simulation reset")
        
    def close(self) -> None:
        """Close the simulation environment."""
        self.stop()
        
        if self.physics_client is not None:
            p.disconnect(self.physics_client)
            self.physics_client = None
            
        logger.info("Simulation environment closed")
        
    def __enter__(self) -> PyBulletSimulator:
        """Context manager entry."""
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()
        
    def __repr__(self) -> str:
        """String representation of the simulator."""
        return f"PyBulletSimulator(robots={len(self.robots)}, objects={len(self.objects)})"
