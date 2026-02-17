"""Modern dexterous robot hand implementation with advanced kinematics and control."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class HandConfig:
    """Configuration for robot hand parameters."""
    
    name: str
    urdf_path: str
    base_link: str = "base_link"
    fingertip_links: List[str] = None
    joint_limits: Dict[str, Tuple[float, float]] = None
    max_velocities: Dict[str, float] = None
    max_forces: Dict[str, float] = None
    
    def __post_init__(self) -> None:
        """Post-initialization validation."""
        if self.fingertip_links is None:
            self.fingertip_links = []
        if self.joint_limits is None:
            self.joint_limits = {}
        if self.max_velocities is None:
            self.max_velocities = {}
        if self.max_forces is None:
            self.max_forces = {}


class DexterousHand:
    """
    Modern dexterous robot hand with advanced kinematics and control capabilities.
    
    This class provides a comprehensive interface for dexterous manipulation
    with support for multiple hand configurations, advanced kinematics,
    and various control algorithms.
    """
    
    def __init__(self, config: HandConfig) -> None:
        """
        Initialize the dexterous robot hand.
        
        Args:
            config: Hand configuration parameters
        """
        self.config = config
        self.model: Optional[pin.Model] = None
        self.data: Optional[pin.Data] = None
        self.joint_names: List[str] = []
        self.fingertip_indices: List[int] = []
        
        # State variables
        self.q: np.ndarray = np.array([])  # Joint positions
        self.dq: np.ndarray = np.array([])  # Joint velocities
        self.tau: np.ndarray = np.array([])  # Joint torques
        
        # Initialize the robot model
        self._load_model()
        self._setup_fingertips()
        
        # Set initial configuration
        self.reset()
        
    def _load_model(self) -> None:
        """Load the robot model from URDF."""
        try:
            urdf_path = Path(self.config.urdf_path)
            if not urdf_path.exists():
                raise FileNotFoundError(f"URDF file not found: {urdf_path}")
                
            self.model = pin.buildModelFromUrdf(str(urdf_path))
            self.data = self.model.createData()
            self.joint_names = [self.model.names[i] for i in range(1, self.model.njoints)]
            
            # Initialize state vectors
            self.q = pin.neutral(self.model)
            self.dq = np.zeros(self.model.nv)
            self.tau = np.zeros(self.model.nv)
            
            logger.info(f"Loaded robot model: {self.config.name}")
            logger.info(f"DOF: {self.model.nv}, Joints: {len(self.joint_names)}")
            
        except Exception as e:
            logger.error(f"Failed to load robot model: {e}")
            raise
            
    def _setup_fingertips(self) -> None:
        """Setup fingertip link indices."""
        self.fingertip_indices = []
        for fingertip_name in self.config.fingertip_links:
            try:
                fingertip_id = self.model.getFrameId(fingertip_name)
                self.fingertip_indices.append(fingertip_id)
                logger.info(f"Added fingertip: {fingertip_name} (ID: {fingertip_id})")
            except Exception as e:
                logger.warning(f"Could not find fingertip link: {fingertip_name}")
                
    @classmethod
    def from_urdf(cls, urdf_path: str, name: str = "robot_hand") -> DexterousHand:
        """
        Create a DexterousHand instance from URDF file.
        
        Args:
            urdf_path: Path to URDF file
            name: Name of the robot hand
            
        Returns:
            DexterousHand instance
        """
        config = HandConfig(name=name, urdf_path=urdf_path)
        return cls(config)
        
    def reset(self, q: Optional[np.ndarray] = None) -> None:
        """
        Reset the robot to initial configuration.
        
        Args:
            q: Initial joint positions (optional)
        """
        if q is None:
            self.q = pin.neutral(self.model)
        else:
            self.q = q.copy()
            
        self.dq = np.zeros(self.model.nv)
        self.tau = np.zeros(self.model.nv)
        
        # Update kinematics
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        
    def forward_kinematics(self, q: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """
        Compute forward kinematics for all fingertip links.
        
        Args:
            q: Joint positions (optional, uses current if None)
            
        Returns:
            Dictionary mapping fingertip names to 4x4 transformation matrices
        """
        if q is not None:
            self.q = q.copy()
            
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        
        fingertip_poses = {}
        for i, fingertip_name in enumerate(self.config.fingertip_links):
            if i < len(self.fingertip_indices):
                fingertip_id = self.fingertip_indices[i]
                pose = self.data.oMf[fingertip_id]
                fingertip_poses[fingertip_name] = pose.homogeneous
        
        return fingertip_poses
        
    def inverse_kinematics(
        self,
        target_poses: Dict[str, np.ndarray],
        q_init: Optional[np.ndarray] = None,
        max_iterations: int = 100,
        tolerance: float = 1e-6
    ) -> Tuple[np.ndarray, bool]:
        """
        Compute inverse kinematics for target fingertip poses.
        
        Args:
            target_poses: Dictionary mapping fingertip names to target 4x4 poses
            q_init: Initial joint configuration
            max_iterations: Maximum IK iterations
            tolerance: Convergence tolerance
            
        Returns:
            Tuple of (joint positions, success flag)
        """
        if q_init is None:
            q_init = self.q.copy()
            
        q = q_init.copy()
        
        for iteration in range(max_iterations):
            # Compute current fingertip poses
            current_poses = self.forward_kinematics(q)
            
            # Compute error
            error = 0.0
            J_total = np.zeros((0, self.model.nv))
            error_total = np.zeros(0)
            
            for fingertip_name, target_pose in target_poses.items():
                if fingertip_name not in current_poses:
                    continue
                    
                current_pose = current_poses[fingertip_name]
                
                # Compute pose error (position + orientation)
                pos_error = target_pose[:3, 3] - current_pose[:3, 3]
                rot_error = pin.log3(target_pose[:3, :3] @ current_pose[:3, :3].T)
                
                fingertip_error = np.concatenate([pos_error, rot_error])
                error_total = np.concatenate([error_total, fingertip_error])
                error += np.linalg.norm(fingertip_error)
                
                # Compute Jacobian
                fingertip_id = self.model.getFrameId(fingertip_name)
                J = pin.computeFrameJacobian(self.model, self.data, q, fingertip_id)
                J_total = np.vstack([J_total, J])
            
            # Check convergence
            if error < tolerance:
                return q, True
                
            # Compute joint update using damped least squares
            damping = 1e-3
            J_pinv = np.linalg.pinv(J_total.T @ J_total + damping * np.eye(self.model.nv)) @ J_total.T
            dq = J_pinv @ error_total
            
            # Update joint positions
            q += dq
            
            # Apply joint limits
            q = self._apply_joint_limits(q)
            
        return q, False
        
    def _apply_joint_limits(self, q: np.ndarray) -> np.ndarray:
        """Apply joint limits to joint positions."""
        q_limited = q.copy()
        
        for i, joint_name in enumerate(self.joint_names):
            if joint_name in self.config.joint_limits:
                q_min, q_max = self.config.joint_limits[joint_name]
                q_limited[i] = np.clip(q_limited[i], q_min, q_max)
                
        return q_limited
        
    def compute_jacobian(self, fingertip_name: str, q: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute the Jacobian matrix for a fingertip.
        
        Args:
            fingertip_name: Name of the fingertip link
            q: Joint positions (optional)
            
        Returns:
            6xN Jacobian matrix
        """
        if q is not None:
            pin.forwardKinematics(self.model, self.data, q)
            
        fingertip_id = self.model.getFrameId(fingertip_name)
        J = pin.computeFrameJacobian(self.model, self.data, q, fingertip_id)
        return J
        
    def compute_dynamics(self, q: Optional[np.ndarray] = None, dq: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """
        Compute robot dynamics (mass matrix, coriolis, gravity).
        
        Args:
            q: Joint positions (optional)
            dq: Joint velocities (optional)
            
        Returns:
            Dictionary containing mass matrix, coriolis, and gravity terms
        """
        if q is not None:
            self.q = q.copy()
        if dq is not None:
            self.dq = dq.copy()
            
        pin.computeAllTerms(self.model, self.data, self.q, self.dq)
        
        return {
            'mass_matrix': self.data.M.copy(),
            'coriolis': self.data.C.copy(),
            'gravity': self.data.g.copy(),
            'nonlinear_effects': self.data.nle.copy()
        }
        
    def get_joint_positions(self) -> np.ndarray:
        """Get current joint positions."""
        return self.q.copy()
        
    def get_joint_velocities(self) -> np.ndarray:
        """Get current joint velocities."""
        return self.dq.copy()
        
    def get_joint_torques(self) -> np.ndarray:
        """Get current joint torques."""
        return self.tau.copy()
        
    def set_joint_positions(self, q: np.ndarray) -> None:
        """Set joint positions and update kinematics."""
        self.q = q.copy()
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        
    def set_joint_velocities(self, dq: np.ndarray) -> None:
        """Set joint velocities."""
        self.dq = dq.copy()
        
    def set_joint_torques(self, tau: np.ndarray) -> None:
        """Set joint torques."""
        self.tau = tau.copy()
        
    def get_fingertip_positions(self) -> Dict[str, np.ndarray]:
        """Get current fingertip positions."""
        poses = self.forward_kinematics()
        positions = {}
        for name, pose in poses.items():
            positions[name] = pose[:3, 3]
        return positions
        
    def get_fingertip_orientations(self) -> Dict[str, np.ndarray]:
        """Get current fingertip orientations as rotation matrices."""
        poses = self.forward_kinematics()
        orientations = {}
        for name, pose in poses.items():
            orientations[name] = pose[:3, :3]
        return orientations
        
    @property
    def n_dof(self) -> int:
        """Number of degrees of freedom."""
        return self.model.nv
        
    @property
    def n_fingers(self) -> int:
        """Number of fingertips."""
        return len(self.fingertip_indices)
        
    def __repr__(self) -> str:
        """String representation of the robot hand."""
        return f"DexterousHand(name='{self.config.name}', dof={self.n_dof}, fingers={self.n_fingers})"
