#!/usr/bin/env python3
"""
Modern Dexterous Manipulation Demo

This script demonstrates the modernized dexterous manipulation framework
with advanced control algorithms, physics simulation, and evaluation metrics.
"""

import numpy as np
import logging
from pathlib import Path
import sys
import argparse
from typing import Dict, List, Optional

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from robots.hand import DexterousHand, HandConfig
from control.controllers import ControlConfig, create_controller
from simulation.simulator import PyBulletSimulator, SimConfig
from utils.evaluation import ManipulationEvaluator, EvaluationResult

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def create_simple_hand() -> DexterousHand:
    """Create a simple robot hand for demonstration."""
    config = HandConfig(
        name="simple_hand",
        urdf_path="robots/urdf/simple_hand.urdf",
        fingertip_links=["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"],
        joint_limits={
            "thumb_joint_1": (-1.57, 1.57),
            "thumb_joint_2": (-1.57, 1.57),
            "thumb_joint_3": (-1.57, 1.57),
            "index_joint_1": (-1.57, 1.57),
            "index_joint_2": (-1.57, 1.57),
            "index_joint_3": (-1.57, 1.57),
            "middle_joint_1": (-1.57, 1.57),
            "middle_joint_2": (-1.57, 1.57),
            "middle_joint_3": (-1.57, 1.57),
            "ring_joint_1": (-1.57, 1.57),
            "ring_joint_2": (-1.57, 1.57),
            "ring_joint_3": (-1.57, 1.57),
            "pinky_joint_1": (-1.57, 1.57),
            "pinky_joint_2": (-1.57, 1.57),
            "pinky_joint_3": (-1.57, 1.57),
        }
    )
    
    return DexterousHand(config)


def run_manipulation_demo(
    controller_type: str = "impedance",
    duration: float = 5.0,
    enable_gui: bool = True
) -> Dict[str, any]:
    """
    Run a manipulation demonstration.
    
    Args:
        controller_type: Type of controller to use
        duration: Duration of the demonstration
        enable_gui: Whether to enable GUI visualization
        
    Returns:
        Dictionary containing demonstration results
    """
    logger.info(f"Starting manipulation demo with {controller_type} controller")
    
    # Create robot hand
    try:
        robot = create_simple_hand()
        logger.info(f"Created robot hand with {robot.n_dof} DOF and {robot.n_fingers} fingers")
    except Exception as e:
        logger.error(f"Failed to create robot hand: {e}")
        return {"success": False, "error": str(e)}
    
    # Create controller
    control_config = ControlConfig(
        kp=100.0,
        kd=10.0,
        max_force=50.0
    )
    
    try:
        controller = create_controller(controller_type, robot, control_config)
        logger.info(f"Created {controller_type} controller")
    except Exception as e:
        logger.error(f"Failed to create controller: {e}")
        return {"success": False, "error": str(e)}
    
    # Create simulation environment
    sim_config = SimConfig(
        enable_gui=enable_gui,
        timestep=0.001
    )
    
    try:
        with PyBulletSimulator(sim_config) as sim:
            # Add robot to simulation
            sim.add_robot(robot, "hand")
            sim.add_controller(controller, "hand")
            
            # Define target positions for fingertips
            target_positions = {
                "thumb_tip": np.array([0.05, 0.05, 0.1]),
                "index_tip": np.array([0.08, 0.0, 0.1]),
                "middle_tip": np.array([0.0, 0.0, 0.12]),
                "ring_tip": np.array([-0.08, 0.0, 0.1]),
                "pinky_tip": np.array([-0.05, -0.05, 0.08])
            }
            
            # Run manipulation task
            results = sim.run_manipulation_task(
                target_positions=target_positions,
                duration=duration,
                robot_name="hand"
            )
            
            logger.info("Manipulation task completed")
            return results
            
    except Exception as e:
        logger.error(f"Simulation failed: {e}")
        return {"success": False, "error": str(e)}


def run_evaluation_benchmark() -> None:
    """Run a comprehensive evaluation benchmark."""
    logger.info("Starting evaluation benchmark")
    
    # Create evaluator
    evaluator = ManipulationEvaluator("results")
    
    # Test different controllers
    controllers = ["impedance", "force", "hybrid", "mpc"]
    
    for controller_type in controllers:
        logger.info(f"Evaluating {controller_type} controller")
        
        try:
            # Run demonstration
            results = run_manipulation_demo(
                controller_type=controller_type,
                duration=3.0,
                enable_gui=False  # Disable GUI for faster evaluation
            )
            
            if results.get("success", False):
                # Create evaluation result
                from utils.evaluation import ManipulationMetrics
                
                metrics = ManipulationMetrics(
                    grasp_success_rate=results.get("tracking_errors", {}).get("success_rate", 0.0),
                    position_rmse=np.mean(list(results.get("tracking_errors", {}).values())) if results.get("tracking_errors") else 0.0,
                    execution_time=results.get("simulation_time", 0.0)
                )
                
                eval_result = EvaluationResult(
                    task_name="finger_positioning",
                    controller_type=controller_type,
                    robot_config="simple_hand",
                    metrics=metrics,
                    trajectory_data=results.get("trajectory_data", [])
                )
                
                evaluator.add_result(eval_result)
                logger.info(f"Added evaluation result for {controller_type}")
            else:
                logger.warning(f"Failed to evaluate {controller_type}: {results.get('error', 'Unknown error')}")
                
        except Exception as e:
            logger.error(f"Error evaluating {controller_type}: {e}")
    
    # Save results and create leaderboard
    evaluator.save_results()
    
    # Create leaderboard
    leaderboard = evaluator.create_leaderboard()
    if not leaderboard.empty:
        logger.info("Evaluation Leaderboard:")
        print(leaderboard.to_string(index=False))
        
        # Save leaderboard
        leaderboard.to_csv("results/leaderboard.csv", index=False)
        logger.info("Leaderboard saved to results/leaderboard.csv")
    else:
        logger.warning("No results to create leaderboard")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Dexterous Manipulation Demo")
    parser.add_argument(
        "--controller",
        choices=["impedance", "force", "hybrid", "mpc"],
        default="impedance",
        help="Controller type to use"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Duration of demonstration in seconds"
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Disable GUI visualization"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run evaluation benchmark"
    )
    
    args = parser.parse_args()
    
    if args.benchmark:
        run_evaluation_benchmark()
    else:
        results = run_manipulation_demo(
            controller_type=args.controller,
            duration=args.duration,
            enable_gui=not args.no_gui
        )
        
        if results.get("success", False):
            logger.info("Demo completed successfully")
            print(f"Task success: {results.get('success', False)}")
            print(f"Tracking errors: {results.get('tracking_errors', {})}")
            print(f"Simulation time: {results.get('simulation_time', 0.0):.2f}s")
        else:
            logger.error(f"Demo failed: {results.get('error', 'Unknown error')}")
            sys.exit(1)


if __name__ == "__main__":
    main()
