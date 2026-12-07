# SOVERIS Hex

### A hexapod driven by a neural colony

SOVERIS Hex is a continuous 3D learning simulation for a six legged robot. Its walking controller is a colony of cooperating neural agents. There is **no central motion model** issuing joint commands: the colony's motor agent produces the 18 joint targets and gait timing, while navigation agents choose movement and rank routes.

![SOVERIS Hex simulation and neural colony dashboard](docs/soveris-ui.png)

The screenshot shows the live robot, sensor views, distributed agent activity, and the route map. The project is currently a **simulation**, not a verified controller for a physical robot.

## How it works

```mermaid
flowchart LR
    S[IMU · joints · feet · stereo · lidar] --> F[Sensor fusion]
    F --> C[Neural colony]
    F --> M[Observed local map]
    M --> P[Feasible route proposals]
    P --> R[Colony path choice agent]
    R --> N[Colony navigation agent]
    C --> N
    C --> G[Colony motor agent]
    N --> G
    G --> A[18 joints + gait timing]
    A --> W[Physics world]
    W --> S
```

- **Distributed colony:** small neural modules exchange named signals for perception, body state, risk, coordination, memory, motor control, and navigation. See [`soveris/agents/manifest.json`](soveris/agents/manifest.json).
- **Walking:** `colony_motor` maps sensed body state and movement intent to joint targets and leg phases. The former central motion policy is not needed for colony control.
- **Navigation:** lidar and stereo build an observed local occupancy map. Geometric search proposes feasible corridors; `colony_path_choice` scores them, and `colony_navigation` decides whether to follow, turn, sidestep, or back away. Route generation is still algorithmic; route **selection** is neural.
- **Learning:** paired physical rollouts adjust the active colony weights with antithetic evolution strategies. A candidate is retained after rolling validation if it improves the measured score without more falls or safety faults. The latest checkpoint includes weights, optimizer state, and random state.
- **Continuity:** training resumes from the saved robot, map, goal, and colony state. The simulation keeps running until stopped; a stuck or fallen robot returns to a saved stable pose.
- **Terrain:** the route world includes rocks to go around, traversable stairs, and scattered brick fragments. Low measured surfaces are treated as terrain and fed to the motor agent for swing clearance.

Safety limits and physical recovery are separate from the learned colony. They guard training and do not act as a hidden central motion policy.

## What is a neural agent?

An agent is a small neural circuit with named input and output signals, its own coefficients, optional recurrent state, and an update period. The colony runtime passes signals between agents rather than asking one large network to do everything. Perception, risk, coordination, leg feedback, route choice, navigation, and motor control can therefore be inspected and trained as separate parts. The agents share a training objective and are saved together in one checkpoint. A small agent is a functional module, not a separate language model or a claim of human-like reasoning.

## ESP32 target and actual size

**Target:** run *inference and the bounded local controller* on an ESP32-S3 board with PSRAM. Train and simulate on a PC, then export tested weights to the device. The current snapshot has **30,635 trainable coefficients across 53 modules**, or **122,540 bytes of float32 values**. The desktop colony allocates about **270 KB of numeric arrays** for its active agents; this excludes Python objects, the map, and rendering. Storing each coefficient in one byte would be about 30.6 KB before scales, biases, activations, map memory, firmware, and sensor buffers. These are desktop measurements and model-size estimates, **not a measured ESP32 RAM or speed result**.

The [ESP32-S3 datasheet](https://documentation.espressif.com/esp32_s3_datasheet_en.pdf) specifies 512 KB on-chip SRAM. Boards with [external PSRAM](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/external-ram.html) give more room for the local map and sensor buffers. [ESP-DL](https://docs.espressif.com/projects/esp-dl/en/latest/introduction/readme.html) provides embedded neural inference and quantization tools, but SOVERIS's custom circuits, signal scheduler, and route map still need an embedded implementation and measured latency.

**Current state:** this repository runs on a PC. It does **not** yet contain ESP32 firmware, an exporter, or a verified board build. The `.npz` training checkpoint and Python/Panda3D simulator cannot be flashed to an ESP32 directly. An ESP32 port must:

1. Export the active agents' weights and circuit structure to a versioned, compact binary or C array; exclude optimizer and simulation state.
2. Implement the supported neuron operations, recurrent state, signal timing, bounded occupancy map, route proposals, and motor command path in ESP-IDF C/C++ (or use ESP-DL only for operations it supports).
3. Check float versus quantized outputs against recorded PC sensor frames, then measure RAM, flash, and worst-case cycle time on the chosen board.
4. Add the actual sensor and actuator drivers and a separate emergency stop before moving a robot.

Once that `firmware/esp32s3` project exists, the normal [ESP-IDF build flow](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/get-started/windows-start-project.html) will be:

```bat
cd firmware\esp32s3
idf.py set-target esp32s3
idf.py build
idf.py -p COMx flash monitor
```

Replace `COMx` with the board's serial port. **These commands are a porting target, not a working build command for the current repository.** The exact board, PSRAM size, servo interface, and sensor models must be chosen before the hardware port can be completed.

## Connecting a real hexapod

Keep one explicit hardware boundary between the colony and the robot:

| Into the colony | Out of the colony |
| --- | --- |
| IMU attitude and angular rate; 18 joint angles and velocities; six foot contact/load signals; lidar ranges; optional camera or depth features; goal in the robot's local frame | 18 bounded joint targets and six gait phase adjustments at the controller rate |

The simulation runs its control loop at **50 Hz** and updates lidar at **10 Hz**. A hardware adapter should timestamp and normalize sensor readings into the same inputs used by `soveris/hexapod_adapter.py`, then convert joint targets into the chosen servo bus protocol. Calibrate joint zero points, direction, limits, and power budget on the real body. Start with logged sensor replay, then hardware in the loop, then tethered low-speed walking. Keep a watchdog, neutral stance, and physical power cut independent of the neural colony. Camera processing may need a companion processor; the ESP32-S3 target is for the colony controller, not an assumption that full stereo vision fits on one chip.

## Continue development with Astra

Give Astra the **repository folder**, not only the screenshot. The checkpoint and `continuation/release_seed` are essential for preserving training. A useful starting request is:

> Read `README.md`, `soveris/hexapod_adapter.py`, `soveris/joint_training.py`, and the colony agent specs. Keep `colony_motor` as the joint controller; do not reintroduce a central motion policy. Implement **[specific change]**, preserve or explicitly migrate `runs_soveris/joint/latest.npz`, and keep `continuation/current.json` portable. Verify `python -m soveris check` and a short headless run. Show what changed and any remaining hardware or training gap.

For simulation changes, start here:

| Change | Main file |
| --- | --- |
| Terrain, stairs, rubble, goals | `soveris/learning_world.py` |
| Lidar mapping, passability, route proposals | `soveris/route_map.py` |
| Navigation actions and sensor features | `soveris/colony_navigation.py` |
| Learned joint and gait outputs | `soveris/colony_motor.py` |
| Reward, rolling validation, checkpoint migration | `soveris/joint_training.py` |
| Sensor-to-agent and agent-to-motor wiring | `soveris/hexapod_adapter.py` |
| Desktop controls and displays | `soveris/ui.py` |

After changing an agent's input, output, or graph layout, update the checkpoint migration path before resuming training. Keep the existing `latest.npz` and release seed as backups; do not overwrite learned weights with random initialization. Start the UI or training manually after reviewing a change.

## Run it

**Windows, Python 3.12 recommended:**

```bat
01_install_soveris.bat
00_SOVERIS.bat
```

The UI opens with learning **off**. Use **Обучение** to start or stop learning, **Учи оттук** to make the visible scene the next training state, and **Изход** to close the application. The trained checkpoint and saved continuation are loaded automatically.

From a terminal, including on Linux with Python, Tk, and Panda3D available:

```bash
python -m venv .venv
# Activate the virtual environment for your shell, then:
python -m pip install -r requirements.txt
python -m soveris check
python -m soveris ui
```

Continue training without the UI:

```bash
python -m soveris train --rounds 0
```

`--rounds 0` continues until you stop it. Ctrl+C saves the current checkpoint. A short simulation without training:

```bash
python -m soveris headless --steps 200 --world routes
```

## What is included

`runs_soveris/joint/latest.npz` is the current colony checkpoint. `runs_soveris/joint/continuation/release_seed/` is the portable physical and neural state from which learning can resume. `soveris/hardware_config.json` holds actuator settings; **no legacy central model weights are required or shipped**. The lightweight biological reference bank used by the current training configuration is in `biological_data/live_library/`.

The full local experiment history, older checkpoints, build caches, videos, and unrelated prototypes are left out of this repository candidate. They remain in the original workspace.

Biological reference snippets are derived from the NeuroMechFly material identified in [`biological_data/manifest.json`](biological_data/manifest.json); its supplied license is kept at [`biological_data/LICENSE`](biological_data/LICENSE).

## License

SOVERIS Hex code and documentation are released under the [MIT License](LICENSE). The included NeuroMechFly-derived reference data retain their separate Apache-2.0 license and attribution above.
