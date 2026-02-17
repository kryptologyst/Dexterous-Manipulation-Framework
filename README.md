# Dexterous Manipulation Framework

Research-focused framework for dexterous manipulation with robotic hands, featuring advanced kinematics, control algorithms, and simulation capabilities.

## ⚠️ DISCLAIMER

**THIS SOFTWARE IS FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY.**

- **NOT FOR REAL-WORLD DEPLOYMENT** without expert safety review
- **NO WARRANTY** - use at your own risk
- **SAFETY CRITICAL** - always test in simulation first
- **HARDWARE LIMITS** - respect velocity, force, and workspace constraints
- **EMERGENCY STOPS** - implement proper safety mechanisms for hardware use

## Quick Start

### Prerequisites

- Python 3.10+
- ROS 2 Humble (optional, for advanced features)
- CUDA-capable GPU (optional, for learning algorithms)

### Installation

```bash
# Clone and install
git clone https://github.com/kryptologyst/Dexterous-Manipulation-Framework.git
cd Dexterous-Manipulation-Framework
pip install -e .

# Install with optional dependencies
pip install -e ".[dev,learning,ros2]"

# Setup pre-commit hooks
pre-commit install
```

### Basic Usage

```python
from src.robots import DexterousHand
from src.control import ImpedanceController
from src.simulation import PyBulletSimulator

# Create robot hand
hand = DexterousHand.from_urdf("robots/shadow_hand.urdf")

# Setup controller
controller = ImpedanceController(hand, kp=100.0, kd=10.0)

# Run simulation
sim = PyBulletSimulator()
sim.add_robot(hand)
sim.run_manipulation_task(target_pose, controller)
```

## Features

### Core Capabilities
- **Multi-finger kinematics**: Forward/inverse kinematics for complex hand configurations
- **Advanced control**: Impedance, force, and hybrid position-force control
- **Physics simulation**: PyBullet integration with realistic contact dynamics
- **Grasp planning**: Antipodal grasp synthesis and quality metrics
- **Trajectory optimization**: Smooth, collision-free manipulation trajectories

### Supported Platforms
- **Shadow Hand**: Full Shadow Hand URDF with 20 DOF
- **Allegro Hand**: 4-finger Allegro Hand configuration
- **Custom hands**: Easy integration of custom URDF models

### Control Algorithms
- **Impedance Control**: Compliant manipulation with adjustable stiffness/damping
- **Hybrid Control**: Position control with force feedback
- **MPC**: Model Predictive Control for optimal manipulation
- **Learning-based**: RL policies for complex manipulation tasks

## Project Structure

```
dexterous-manipulation/
├── src/                    # Core source code
│   ├── robots/            # Robot models and kinematics
│   ├── control/           # Control algorithms
│   ├── planning/          # Motion and grasp planning
│   ├── simulation/        # Physics simulation
│   ├── perception/        # Vision and sensing
│   ├── learning/          # RL and learning algorithms
│   └── utils/             # Utilities and helpers
├── robots/                # URDF models and meshes
├── config/                # Configuration files
├── launch/                # ROS 2 launch files
├── data/                  # Datasets and logs
├── scripts/               # Utility scripts
├── notebooks/             # Jupyter notebooks
├── tests/                 # Unit tests
├── assets/                # Visualizations and demos
└── demo/                  # Interactive demos
```

## Configuration

The framework uses Hydra for configuration management:

```yaml
# config/default.yaml
robot:
  type: shadow_hand
  urdf_path: robots/shadow_hand.urdf
  
control:
  type: impedance
  kp: 100.0
  kd: 10.0
  
simulation:
  physics_engine: pybullet
  timestep: 0.001
  gravity: [0, 0, -9.81]
```

## Evaluation Metrics

### Manipulation Performance
- **Grasp Success Rate**: Percentage of successful grasps
- **Position Accuracy**: RMSE of fingertip positions
- **Force Tracking**: RMSE of contact forces
- **Smoothness**: Jerk and acceleration metrics
- **Energy Efficiency**: Total control effort

### Control Performance
- **Tracking Error**: RMSE of joint trajectories
- **Settling Time**: Time to reach steady state
- **Overshoot**: Maximum deviation from target
- **Stability Margins**: Phase and gain margins

## Demos

### Interactive Demo
```bash
streamlit run demo/manipulation_demo.py
```

### ROS 2 Launch
```bash
ros2 launch dexterous_manipulation manipulation_demo.launch.py
```

### Jupyter Notebooks
```bash
jupyter notebook notebooks/
```

## Safety Guidelines

### Simulation Safety
- Always test new algorithms in simulation first
- Use dry-run mode for trajectory validation
- Implement velocity and force limits
- Monitor for self-collisions

### Hardware Safety (Expert Review Required)
- Implement emergency stop mechanisms
- Use certified safety-rated hardware
- Follow ISO 10218 and ISO/TS 15066 standards
- Conduct risk assessment before deployment
- Implement proper guarding and interlocks

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes with proper tests
4. Run linting and tests: `pre-commit run --all-files`
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{dexterous_manipulation,
  title={Dexterous Manipulation Framework},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Dexterous-Manipulation-Framework}
}
```
# Dexterous-Manipulation-Framework
