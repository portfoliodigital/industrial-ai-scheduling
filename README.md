# Industrial AI Scheduling

**Research, Simulation and Optimization**

An independent research and development project focused
on intelligent industrial production scheduling,
discrete-event simulation, mathematical optimization,
and learning-based decision-making.

## Research Objectives

- Investigate industrial production scheduling problems.
- Explore discrete-event simulation and industrial constraints.
- Evaluate traditional and learning-based optimization methods.
- Investigate graph-based representations of production systems.
- Explore reinforcement learning for scheduling decisions.
- Analyze model generalization across production scenarios.
- Develop reproducible benchmarking workflows.
- Implement and evaluate independent research extensions.

## Technical Roadmap

| Domain | Technologies and Methods |
|---|---|
| Programming | Python |
| Development Infrastructure | Linux, WSL2, Git, uv |
| Industrial Simulation | JobShopLab, Discrete-Event Simulation |
| Discrete Optimization | JSSP, Dispatching Rules, CP-SAT |
| Graph-Based Learning | GNN, Message Passing |
| Reinforcement Learning | PPO, Offline RL |
| Model Evaluation | Benchmarking, Generalization |
| Data Management | SQL, DuckDB |
| Software Engineering | Modular Design, Automated Testing |

The technical roadmap describes planned research areas.
Implemented methods and measured results are documented
separately as development progresses.

## Development Environment

| Component | Version |
|---|---|
| Linux | Ubuntu 22.04.5 LTS |
| Python | 3.12.16 |
| uv | 0.13.12 |
| Git | 2.34.1 |
| Computing Platform | CPU |

External research repositories are maintained separately,
with isolated Python environments planned for each framework.

## Project Structure

| Directory | Description |
|---|---|
| docs/modules | Technical development documentation |
| docs/architecture | Software architecture analysis |
| docs/research | Research questions and methods |
| src | Independent software implementations |
| experiments | Reproducible experiments |
| configs | Experiment configurations |
| tests | Automated software tests |
| results | Selected experimental results |
| figures | Scientific visualizations |
| notebooks | Exploratory analysis |
| scripts | Development and automation utilities |

External research software is maintained locally under
`external/` and excluded from this repository.

## Technical Documentation

Technical documentation is maintained in German.
Source code, comments, experiment configurations,
and scientific visualizations are maintained in English.

| Module | Topic | Status |
|---|---|---|
| 01 | [Development Environment](docs/modules/Module_01_Development_Environment_DE.md) | Documented |
| 02 | [Git and GitHub](docs/modules/Module_02_Git_and_GitHub_DE.md) | Documented |
| 03 | JobShopLab Architecture and Simulation | Planned |
| 04 | Production Scheduling and Discrete Optimization | Planned |
| 05 | Graph Neural Networks | Planned |
| 06 | Reinforcement Learning and PPO | Planned |
| 07 | Pretrained Model Inference | Planned |
| 08 | Benchmarking and Evaluation | Planned |
| 09 | Generalization and Research Extensions | Planned |

## Development Status

### Phase 1 - Development Infrastructure

- [x] Linux development environment
- [x] Python installation
- [x] Package management with uv
- [x] Modular project structure
- [x] External research repository setup
- [x] Git version control
- [x] GitHub SSH authentication

### Phase 2 - Industrial Simulation

- [ ] Framework dependency installation
- [ ] JobShopLab architecture analysis
- [ ] Production scheduling simulation
- [ ] Industrial constraint modeling
- [ ] Independent simulation experiments

### Phase 3 - Optimization and Artificial Intelligence

- [ ] Traditional scheduling algorithms
- [ ] Constraint-based optimization
- [ ] Graph-based representations
- [ ] Reinforcement Learning
- [ ] Pretrained model inference

### Phase 4 - Experimental Evaluation

- [ ] Solver benchmarking
- [ ] Generalization analysis
- [ ] Distribution shift experiments
- [ ] Independent research extensions
- [ ] Scientific visualization

## Reproducibility

Experimental workflows aim to document:

- Software and dependency versions
- External repository commit hashes
- Experimental configurations
- Random seeds
- Hardware and runtime conditions
- Evaluation metrics
- Measured experimental results

## Research Foundations

This independent project builds on publicly available
scientific research and open-source software.

External implementations remain attributed to their
original authors and are subject to their respective
software licenses.

See [Research References](REFERENCES.md) for sources.

## Portfolio

https://portfoliodigital.github.io/

## Project Status

Active research and development.

The repository will be extended with independent
implementations, automated tests, reproducible experiments,
and measured benchmark results.
