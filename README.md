# Adaptive Traffic Signal Control Using DQN

This repository contains a Deep Q-Network (DQN) based traffic signal controller built on top of SUMO and TraCI for a single intersection model of Baneshwor, Kathmandu.

The project trains a reinforcement learning agent to choose one of four traffic light phases based on the current traffic state, then compares the learned controller against SUMO's fixed-time controller.

## Project Structure

The main working code is inside `TLCS/`.

```text
Deep-QLearning-Agent-for-Traffic-Signal-Control/
├── README.md
└── TLCS/
    ├── training_main.py
    ├── testing_main.py
    ├── fixedtime_testing.py
    ├── training_simulation.py
    ├── testing_simulation.py
    ├── model.py
    ├── memory.py
    ├── generator.py
    ├── visualization.py
    ├── utils.py
    ├── evaluation.py
    ├── comparison.py
    ├── training_settings.ini
    ├── testing_settings.ini
    ├── intersection/
    ├── models/
    └── comparison/
```

## How The Project Works

At a high level, the system follows this loop:

1. Generate vehicle routes for one SUMO episode.
2. Start the SUMO simulation through TraCI.
3. Observe the current state of incoming traffic.
4. Choose one of four signal phases.
5. Apply that phase in SUMO.
6. Measure the reward from the change in waiting time.
7. Store experience in replay memory.
8. Train the neural network from replay samples.
9. Save plots, data files, and trained models.

### Training Flow

Training starts from `TLCS/training_main.py`.

- Loads settings from `training_settings.ini`
- Configures SUMO command arguments
- Creates:
  - the DQN model
  - replay memory
  - traffic generator
  - visualization helper
  - training simulation
- Runs multiple episodes
- Saves:
  - `trained_model.h5`
  - training plots
  - copied training config

### Testing Flow

Testing starts from `TLCS/testing_main.py`.

- Loads a saved model
- Runs one deterministic simulation episode
- Saves:
  - reward plot
  - queue plot
  - average waiting time plot
  - copied testing config

### Fixed-Time Baseline

`TLCS/fixedtime_testing.py` runs the same simulation without RL control and lets SUMO's static traffic light logic control the intersection.

This is used as the baseline for comparison.

## File-By-File Explanation

### Main Entry Files

#### `TLCS/training_main.py`
Runs the complete training session.

Important responsibilities:
- Reads training config
- Creates all training objects
- Runs episode loop
- Applies epsilon-greedy exploration schedule
- Saves final model and training plots

Important code path:
- `Simulation.run(episode, epsilon)` is called once per training episode.

#### `TLCS/testing_main.py`
Runs one test episode using a trained model.

Important responsibilities:
- Loads the selected trained model
- Runs one evaluation episode
- Exports queue, reward, and waiting-time data
- Prints summary statistics

#### `TLCS/fixedtime_testing.py`
Runs the same environment with fixed-time control.

Important responsibilities:
- Uses the same generated traffic pattern
- Collects queue and waiting statistics
- Saves baseline plots for comparison

### Simulation Logic

#### `TLCS/training_simulation.py`
Contains the training-time interaction between the DQN agent and SUMO.

This is the most important file in the project.

Important functions:

- `run(episode, epsilon)`
  - generates traffic for one episode
  - starts SUMO
  - repeatedly observes state, computes reward, chooses action, and simulates steps
  - stores transitions in replay memory
  - trains the model after the episode

- `_get_state()`
  - converts current traffic into an 80-dimensional binary state vector
  - groups incoming lanes into 8 lane groups
  - divides each group into 10 distance cells
  - marks whether a cell is occupied

- `_collect_waiting_times()`
  - tracks accumulated waiting time of vehicles on incoming roads
  - used to compute reward

- `_choose_action(state, epsilon)`
  - epsilon-greedy decision rule
  - random action during exploration
  - argmax Q-value during exploitation

- `_set_green_phase(action_number)`
  - maps action `0..3` to the four SUMO traffic light phases of junction `J1`

- `_simulate(steps_todo)`
  - advances SUMO one step at a time
  - accumulates queue and delay statistics

- `_replay()`
  - samples experiences from memory
  - computes Q-learning target values
  - trains the neural network on the sampled batch

- `_save_episode_stats()`
  - stores per-episode reward, delay, and queue metrics for plotting

#### `TLCS/testing_simulation.py`
Contains the testing-time version of the simulation loop.

It is similar to the training simulation, but:
- does not use replay memory
- does not train the network
- always chooses the best known action
- saves per-step test statistics

Important functions:

- `run(episode)`
- `_get_state()`
- `_collect_waiting_times()`
- `_get_average_waiting_time()`
- `_choose_action(state)`
- `_set_green_phase(action_number)`
- `_simulate(steps_todo)`

### Reinforcement Learning Components

#### `TLCS/model.py`
Defines the neural network used for Q-value approximation.

Classes:

- `TrainModel`
  - used during training
  - builds the dense neural network
  - predicts Q-values
  - trains on batches
  - saves trained model

- `TestModel`
  - used during evaluation
  - loads `trained_model.h5`
  - predicts Q-values from a saved model

Important functions:

- `TrainModel._build_model(num_layers, width)`
  - creates a fully connected Keras model

- `predict_one(state)`
  - predicts Q-values for one state

- `predict_batch(states)`
  - predicts Q-values for a batch of states

- `train_batch(states, q_sa)`
  - performs one training step on updated targets

- `save_model(path)`
  - saves the `.h5` model and architecture image

#### `TLCS/memory.py`
Implements replay memory.

Important functions:

- `add_sample(sample)`
  - appends a transition
  - removes the oldest transition if memory is full

- `get_samples(n)`
  - randomly samples a batch
  - returns an empty list until the minimum memory size is reached

### Traffic Generation

#### `TLCS/generator.py`
Generates `intersection/episode_routes.rou.xml` for each episode.

Important functions:

- `generate_routefile(seed)`
  - seeds NumPy for reproducibility
  - creates departure times from a Weibull distribution
  - randomly assigns straight or turning routes
  - writes the route XML consumed by SUMO

Traffic generation logic:
- 75% of vehicles go straight
- 25% turn
- all generated vehicles currently use one standard vehicle type

### Configuration and Utility Files

#### `TLCS/utils.py`
Handles configuration loading, SUMO setup, and output paths.

Important functions:

- `import_train_configuration(config_file)`
  - reads all training hyperparameters from INI

- `import_test_configuration(config_file)`
  - reads test settings from INI

- `set_sumo(gui, sumocfg_file_name, max_steps)`
  - checks `SUMO_HOME`
  - chooses `sumo` or `sumo-gui`
  - builds the command line used by TraCI

- `set_train_path(models_path_name)`
  - creates a new numbered model directory such as `models/model_16/`

- `set_test_path(models_path_name, model_n)`
  - locates an existing trained model
  - creates the `test/` output folder for that model

#### `TLCS/training_settings.ini`
Defines training parameters.

Important settings:
- `total_episodes`
- `max_steps`
- `n_cars_generated`
- `green_duration`
- `yellow_duration`
- `num_layers`
- `width_layers`
- `batch_size`
- `training_epochs`
- `memory_size_min`
- `memory_size_max`
- `num_states`
- `num_actions`
- `gamma`

#### `TLCS/testing_settings.ini`
Defines test parameters.

Important settings:
- `max_steps`
- `n_cars_generated`
- `episode_seed`
- `green_duration`
- `yellow_duration`
- `model_to_test`

### Visualization and Analysis

#### `TLCS/visualization.py`
Saves plots and their raw numeric data.

Important function:

- `save_data_and_plot(data, filename, xlabel, ylabel)`
  - saves a PNG plot
  - saves matching text data in `plot_<name>_data.txt`

#### `TLCS/evaluation.py`
Offline metric calculator for saved queue files.

Important functions:

- `load_data(filepath)`
- `calculate_delay_metrics(queue_data, step_time=1.0)`
- `calculate_stability(queue_data, window=500)`
- `congestion_ratio(queue_data, threshold=50)`
- `calculate_metrics(queue_data, name="Model")`
- `print_metrics(metrics)`
- `compare_models(baseline, model)`

#### `TLCS/comparison.py`
Loads saved RL and fixed-time results and produces comparison plots.

Important function:

- `load_data(filepath)`

This file is mainly for post-processing saved result files.

### SUMO Files

#### `TLCS/intersection/baneswor_final.net.xml`
Defines the road network and traffic light logic.

Contains:
- lane geometry
- edge definitions
- junction definitions
- signal phases
- connection definitions

#### `TLCS/intersection/simubaneswor.sumocfg`
SUMO configuration file.

Links:
- the network file
- the generated route file

#### `TLCS/intersection/episode_routes.rou.xml`
Generated route file for the current episode.

This file is overwritten every episode by `generator.py`.

### Output Folders

#### `TLCS/models/`
Stores trained models and training/test outputs.

Typical contents:
- `trained_model.h5`
- `model_structure.png`
- `plot_reward.png`
- `plot_queue.png`
- `plot_delay.png`
- `test/`

#### `TLCS/comparison/`
Stores fixed-time baseline results and comparison charts.

## State, Action, Reward

### State

The state is an 80-element vector.

It is built from:
- 8 grouped incoming lane groups
- 10 distance cells per group

Each cell is:
- `1` if occupied
- `0` if empty

### Actions

There are 4 actions:
- action `0` -> phase 0
- action `1` -> phase 1
- action `2` -> phase 2
- action `3` -> phase 3

### Reward

Reward is based on the change in cumulative waiting time:

```text
reward = old_total_wait - current_total_wait
```

If waiting time goes down, reward improves.
If waiting time grows, reward becomes negative.

## Important Notes About The Current Implementation

- This project uses a single isolated intersection.
- The RL controller selects among 4 predefined phases.
- The replay memory and DQN are standard, single-network Q-learning components.
- The state representation is occupancy-based, not image-based.
- `yellow_duration` exists in config, but `_set_yellow_phase()` is currently empty in both simulation files. The code still pauses for yellow duration, but no explicit yellow signal phase is applied.
- Traffic is generated synthetically with a Weibull arrival pattern in `generator.py`.

## How To Run

Run commands from inside `TLCS/`.

### 1. Train

```bash
python3 training_main.py
```

### 2. Test a Saved Model

Set `model_to_test` in `testing_settings.ini`, then run:

```bash
python3 testing_main.py
```

### 3. Run Fixed-Time Baseline

```bash
python3 fixedtime_testing.py
```

### 4. Generate Offline Comparison

```bash
python3 comparison.py
```

### 5. Run Offline Evaluation

```bash
python3 evaluation.py
```

## Environment Requirements

You need:

- Python 3
- SUMO installed
- `SUMO_HOME` set correctly
- TensorFlow / Keras
- NumPy
- Matplotlib
- TraCI / SUMO Python tools

Example:

```bash
export SUMO_HOME=/path/to/sumo
cd TLCS
python3 training_main.py
```

## Recommended Reading Order For New Contributors

If you want to understand the code quickly, read files in this order:

1. `TLCS/training_main.py`
2. `TLCS/training_simulation.py`
3. `TLCS/model.py`
4. `TLCS/generator.py`
5. `TLCS/testing_main.py`
6. `TLCS/testing_simulation.py`
7. `TLCS/utils.py`
8. `TLCS/fixedtime_testing.py`

That sequence will show the full training and testing pipeline from top level down to the helper functions.
