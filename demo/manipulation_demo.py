"""
Interactive Streamlit demo for dexterous manipulation.

This provides a web-based interface for exploring the manipulation framework.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from robots.hand import DexterousHand, HandConfig
from control.controllers import ControlConfig, create_controller
from simulation.simulator import PyBulletSimulator, SimConfig
from utils.evaluation import ManipulationEvaluator

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Dexterous Manipulation Demo",
    page_icon="🤖",
    layout="wide"
)

# Title and description
st.title("🤖 Dexterous Manipulation Framework")
st.markdown("""
A modern framework for dexterous manipulation with robotic hands, featuring:
- Advanced control algorithms (Impedance, Force, Hybrid, MPC)
- Physics simulation with PyBullet
- Comprehensive evaluation metrics
- Real-time visualization
""")

# Sidebar controls
st.sidebar.header("Configuration")

# Controller selection
controller_type = st.sidebar.selectbox(
    "Controller Type",
    ["impedance", "force", "hybrid", "mpc"],
    help="Select the control algorithm to use"
)

# Simulation parameters
st.sidebar.subheader("Simulation Parameters")
duration = st.sidebar.slider("Duration (s)", 1.0, 10.0, 5.0, 0.5)
enable_gui = st.sidebar.checkbox("Enable GUI", value=True)

# Control parameters
st.sidebar.subheader("Control Parameters")
kp = st.sidebar.slider("Position Stiffness (Kp)", 10.0, 500.0, 100.0, 10.0)
kd = st.sidebar.slider("Velocity Damping (Kd)", 1.0, 50.0, 10.0, 1.0)
max_force = st.sidebar.slider("Max Force (N)", 10.0, 200.0, 50.0, 10.0)

# Target positions
st.sidebar.subheader("Target Positions")
st.sidebar.markdown("Set target positions for each fingertip:")

target_positions = {}
fingertips = ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"]

for fingertip in fingertips:
    col1, col2, col3 = st.sidebar.columns(3)
    with col1:
        x = st.number_input(f"{fingertip} X", -0.2, 0.2, 0.05, 0.01, key=f"{fingertip}_x")
    with col2:
        y = st.number_input(f"{fingertip} Y", -0.2, 0.2, 0.0, 0.01, key=f"{fingertip}_y")
    with col3:
        z = st.number_input(f"{fingertip} Z", 0.0, 0.3, 0.1, 0.01, key=f"{fingertip}_z")
    
    target_positions[fingertip] = np.array([x, y, z])

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("Simulation Visualization")
    
    # Placeholder for simulation visualization
    simulation_placeholder = st.empty()
    
    # Run simulation button
    if st.button("🚀 Run Simulation", type="primary"):
        with st.spinner("Running simulation..."):
            try:
                # Create robot hand
                config = HandConfig(
                    name="simple_hand",
                    urdf_path="robots/urdf/simple_hand.urdf",
                    fingertip_links=fingertips,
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
                
                robot = DexterousHand(config)
                
                # Create controller
                control_config = ControlConfig(
                    kp=kp,
                    kd=kd,
                    max_force=max_force
                )
                
                controller = create_controller(controller_type, robot, control_config)
                
                # Create simulation
                sim_config = SimConfig(
                    enable_gui=enable_gui,
                    timestep=0.001
                )
                
                with PyBulletSimulator(sim_config) as sim:
                    sim.add_robot(robot, "hand")
                    sim.add_controller(controller, "hand")
                    
                    # Run manipulation task
                    results = sim.run_manipulation_task(
                        target_positions=target_positions,
                        duration=duration,
                        robot_name="hand"
                    )
                    
                    # Store results in session state
                    st.session_state.simulation_results = results
                    
                    st.success("Simulation completed successfully!")
                    
            except Exception as e:
                st.error(f"Simulation failed: {str(e)}")
                logger.error(f"Simulation error: {e}")

with col2:
    st.header("Results")
    
    # Display results if available
    if hasattr(st.session_state, 'simulation_results'):
        results = st.session_state.simulation_results
        
        # Success metrics
        st.subheader("Success Metrics")
        success = results.get("success", False)
        st.metric("Task Success", "✅ Yes" if success else "❌ No")
        
        # Tracking errors
        tracking_errors = results.get("tracking_errors", {})
        if tracking_errors:
            st.subheader("Tracking Errors (m)")
            for fingertip, error in tracking_errors.items():
                st.metric(fingertip.replace("_", " ").title(), f"{error:.4f}")
        
        # Performance metrics
        st.subheader("Performance")
        sim_time = results.get("simulation_time", 0.0)
        avg_step_time = results.get("average_step_time", 0.0)
        
        st.metric("Simulation Time", f"{sim_time:.2f}s")
        st.metric("Avg Step Time", f"{avg_step_time*1000:.2f}ms")
        
        # Trajectory data
        trajectory_data = results.get("trajectory_data", [])
        if trajectory_data:
            st.subheader("Trajectory Analysis")
            
            # Extract trajectory data
            times = [point['time'] for point in trajectory_data]
            fingertip_trajectories = {}
            
            for fingertip in fingertips:
                fingertip_trajectories[fingertip] = [
                    point['fingertip_positions'].get(fingertip, [0, 0, 0])
                    for point in trajectory_data
                ]
            
            # Create trajectory plot
            fig = go.Figure()
            
            for fingertip, trajectory in fingertip_trajectories.items():
                if trajectory and len(trajectory[0]) == 3:
                    trajectory = np.array(trajectory)
                    fig.add_trace(go.Scatter3d(
                        x=trajectory[:, 0],
                        y=trajectory[:, 1],
                        z=trajectory[:, 2],
                        mode='lines+markers',
                        name=fingertip.replace("_", " ").title(),
                        line=dict(width=3),
                        marker=dict(size=2)
                    ))
            
            fig.update_layout(
                title="Fingertip Trajectories",
                scene=dict(
                    xaxis_title="X (m)",
                    yaxis_title="Y (m)",
                    zaxis_title="Z (m)"
                ),
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)

# Evaluation section
st.header("Evaluation Benchmark")
st.markdown("Run comprehensive evaluation across different controllers.")

if st.button("📊 Run Benchmark"):
    with st.spinner("Running evaluation benchmark..."):
        try:
            # Create evaluator
            evaluator = ManipulationEvaluator("results")
            
            # Test different controllers
            controllers = ["impedance", "force", "hybrid", "mpc"]
            results_data = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, controller_type in enumerate(controllers):
                status_text.text(f"Evaluating {controller_type} controller...")
                
                try:
                    # Run demonstration
                    results = run_manipulation_demo(
                        controller_type=controller_type,
                        duration=2.0,
                        enable_gui=False
                    )
                    
                    if results.get("success", False):
                        tracking_errors = results.get("tracking_errors", {})
                        avg_error = np.mean(list(tracking_errors.values())) if tracking_errors else 0.0
                        
                        results_data.append({
                            'Controller': controller_type.title(),
                            'Success Rate': 1.0 if results.get("success", False) else 0.0,
                            'Avg Position Error (m)': avg_error,
                            'Simulation Time (s)': results.get("simulation_time", 0.0),
                            'Avg Step Time (ms)': results.get("average_step_time", 0.0) * 1000
                        })
                    
                except Exception as e:
                    logger.error(f"Error evaluating {controller_type}: {e}")
                
                progress_bar.progress((i + 1) / len(controllers))
            
            status_text.text("Benchmark completed!")
            
            if results_data:
                # Create results DataFrame
                df = pd.DataFrame(results_data)
                
                # Display results table
                st.subheader("Benchmark Results")
                st.dataframe(df, use_container_width=True)
                
                # Create comparison charts
                col1, col2 = st.columns(2)
                
                with col1:
                    fig_success = px.bar(
                        df, x='Controller', y='Success Rate',
                        title='Success Rate by Controller',
                        color='Success Rate',
                        color_continuous_scale='RdYlGn'
                    )
                    st.plotly_chart(fig_success, use_container_width=True)
                
                with col2:
                    fig_error = px.bar(
                        df, x='Controller', y='Avg Position Error (m)',
                        title='Average Position Error by Controller',
                        color='Avg Position Error (m)',
                        color_continuous_scale='Reds'
                    )
                    st.plotly_chart(fig_error, use_container_width=True)
                
                # Performance comparison
                fig_perf = px.scatter(
                    df, x='Simulation Time (s)', y='Avg Step Time (ms)',
                    color='Controller', size='Success Rate',
                    title='Performance Comparison',
                    hover_data=['Avg Position Error (m)']
                )
                st.plotly_chart(fig_perf, use_container_width=True)
                
            else:
                st.warning("No benchmark results available")
                
        except Exception as e:
            st.error(f"Benchmark failed: {str(e)}")
            logger.error(f"Benchmark error: {e}")

# Footer
st.markdown("---")
st.markdown("""
**⚠️ DISCLAIMER**: This software is for research and educational purposes only. 
Not for real-world deployment without expert safety review.
""")

# Helper function for running manipulation demo
def run_manipulation_demo(controller_type: str, duration: float, enable_gui: bool) -> dict:
    """Run a manipulation demonstration."""
    try:
        # Create robot hand
        config = HandConfig(
            name="simple_hand",
            urdf_path="robots/urdf/simple_hand.urdf",
            fingertip_links=fingertips,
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
        
        robot = DexterousHand(config)
        
        # Create controller
        control_config = ControlConfig(
            kp=kp,
            kd=kd,
            max_force=max_force
        )
        
        controller = create_controller(controller_type, robot, control_config)
        
        # Create simulation
        sim_config = SimConfig(
            enable_gui=enable_gui,
            timestep=0.001
        )
        
        with PyBulletSimulator(sim_config) as sim:
            sim.add_robot(robot, "hand")
            sim.add_controller(controller, "hand")
            
            # Define target positions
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
            
            return results
            
    except Exception as e:
        logger.error(f"Demo error: {e}")
        return {"success": False, "error": str(e)}
