<p align="center">
  <img src="assets/openxvs_hero_banner.svg" alt="OpenXVS v1.1.3" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/fahrifurkansagir/OpenXVS/actions/workflows/xvs_core_ci.yml"><img src="https://github.com/fahrifurkansagir/OpenXVS/actions/workflows/xvs_core_ci.yml/badge.svg" alt="Full-Stack CI" /></a>
  <a href="https://github.com/fahrifurkansagir/OpenXVS/actions/workflows/xvs_edge_arm64_oci.yml"><img src="https://github.com/fahrifurkansagir/OpenXVS/actions/workflows/xvs_edge_arm64_oci.yml/badge.svg" alt="ARM64 Edge OCI" /></a>
  <img src="https://img.shields.io/badge/Rust-no__std%20%7C%20forbid(unsafe)-475569?style=flat-square&logo=rust&logoColor=white" alt="Rust no_std" />
  <img src="https://img.shields.io/badge/License-Apache--2.0%20%2B%20NOTICE-334155?style=flat-square" alt="Apache-2.0 + NOTICE" />
  <img src="https://img.shields.io/badge/Copyleft-Zero--GPL-0F766E?style=flat-square" alt="Zero-GPL" />
  <img src="https://img.shields.io/badge/Pure--Rust%20SIL-ArduPlane%204.7.3%20(0%20Python)-1D4ED8?style=flat-square" alt="Pure-Rust ArduPlane 4.7.3 SIL" />
</p>

OpenXVS is an open-source, pure-Rust autonomous aviation stack for GPS-denied visual navigation, optical/thermal detect-and-avoid, and formally verified flight safety.

<p align="center"><a href="https://github.com/fahrifurkansagir/OpenXVS/releases/tag/v1.1.3"><img src="assets/openxvs_demo_preview.gif" alt="OpenXVS v1.1.3 Studio demonstration preview" width="800" /></a></p>

<p align="center"><em>Release v1.1.3 videos &mdash; <a href="https://github.com/fahrifurkansagir/OpenXVS/releases/tag/v1.1.3">watch the 64 s HD story demo (<code>openxvs_v1.1.3_demo.mp4</code>, 4.16 MiB) and 44 s plain-English 9-clip real-video proof reel (<code>openxvs_v1.1.3_real_video_benchmark.mp4</code>, 3.89 MiB)</a>.</em></p>

## What OpenXVS Does

- **GPS-Denied Navigation & Bare-Metal GNC:** Matches live downward imagery against reference maps, catches GPS spoofing with a dual-bank Kalman filter and 8-directional CUSUM monitor, and executes bare-metal `#![no_std]` geometric GNC (`xvs-gnc`: datum/baro guards, oblique homography, 4-DoF PnPL + 5 Hz approach EKF, and horizon tiling).
- **Optical & Thermal Detect-and-Avoid:** Tracks non-cooperative airborne traffic and landing corridors with passive EO/LWIR ONNX models guarded by native-resolution shutter-freeze, dead-pixel, and dual-blind fail-closed monitors.
- **Formally Verified Safety Kernel & Pure-Rust MAVLink 2.0:** Isolates flight-safety decisions in a bare-metal `#![no_std]` Rust Simplex Runtime Assurance core (`88 KB` Flash, `0 B` heap) paired with zero-dependency Pure-Rust ArduPilot & PX4 MAVLink 2.0 (`xvs-mavlink`) and a tamper-evident SHA-256 flight recorder.

## OpenXVS Studio

| 3D Collision Avoidance | G1000 Glass Cockpit | 360° 6-Camera Dome & Spoof Shield |
| :---: | :---: | :---: |
| ![3D Collision Avoidance](assets/studio_chase.png) | ![G1000 Glass Cockpit](assets/studio_cockpit.png) | ![360° 6-Camera Dome & Spoof Shield](assets/studio_6cam.png) |

## Verified Highlights (`v1.1.3`)

| Capability | Verified `v1.1.3` Evidence |
| :--- | :--- |
| **Bare-Metal `xvs-mavlink` & `xvs-gnc`** | **`no_std` Pure-Rust `xvs-mavlink`** (ArduPilot + PX4 `#102/#331`, `0` external deps, `12/12` byte-exact wire parity, live `ArduPlane 4.7.3` UDP `ACK 42007=0` with **`0` Python**) & **`xvs-gnc`** (**`< 1.3e-11` parity**, up to **`617x` faster** `7.35 us` PnPL-4DoF) |
| **Pure-Rust Edge CLI & ONNX** | **`108 ms` p50** (`121.7 ms` p95) 3-model `--eval-frames` on real up-to-1080p footage (`1.70 MiB` CLI with `--mavlink-selftest` & `--sil-smoke`, `6/6` SHA-256 ONNX weights, `0` deadline misses in `5 Hz` soak, Orin `build_trt_engines.sh`) |
| **9-Clip Real-Video & Compound SIL** | `9` open-licensed aviation clips (`2.15x–2.50x` BGR-to-RGB inlier lift, `1`-frame FPN/noise catch, **`0` HMI**) + **`8/8` simultaneous 4-fault `ArduPlane 4.7.3` SIL** (`15 m/s` crosswind, `9.0 s` spoof catch, `0` `#84`) |
| **Bare-Metal Formal Kernel & RTA** | **`26/26` Kani CBMC proofs live in CI** + 7-crate `thumbv7em-none-eabi` checks, Apalache TLA+ unbounded (`N=2/3`), QEMU Cortex-M7 `10,000` ticks (`88 KB` Flash, `0 B` heap), `0.038 ms` p95 wait-free Studio RTA |
| **Test Suites & Supply-Chain Hygiene** | **`99` Rust tests (`25+25+28+21`)**, **`720+` Python tests**, **`15` Studio Vitest specs**, **`0` Clippy warnings** (`-D warnings`), `0` GPL dependencies, `0` host-path leaks |

## Quick Start

### 1. Run Prebuilt Windows Evaluation Bundles (Zero Setup)

Download from [GitHub Release `v1.1.3`](https://github.com/fahrifurkansagir/OpenXVS/releases/tag/v1.1.3) and verify against `SHA256SUMS.txt`:

- **3D Workstation:** Unzip `OpenXVS-Studio-Win64-v1.1.3.zip` and double-click `openxvs-studio.exe`.
- **Headless Edge CLI (zero env vars required):** Unzip `OpenXVS-Edge-CLI-Win64-v1.1.3.zip` and run:

```powershell
.\openxvs-edge-infer.exe --self-check --require-models
.\openxvs-edge-infer.exe --mavlink-selftest
.\openxvs-edge-infer.exe --eval-frames samples\frames --mode all --out report.json --tape eval_tape.ndjson
.\openxvs-edge-infer.exe --replay eval_tape.ndjson
.\openxvs-edge-infer.exe --replay samples\mission_flight_tape.ndjson
```

### 2. Build & Verify from Source

```bash
cargo test --manifest-path xvs-mavlink/Cargo.toml --locked
cargo test --manifest-path xvs-gnc/Cargo.toml --locked
cargo test --manifest-path docker/edge-infer/Cargo.toml --locked
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml --locked
pytest -q
```

## Repository Map

| Path | Role |
| :--- | :--- |
| `xvs-mavlink/` | Standalone `#![no_std]` `#![forbid(unsafe_code)]` Pure-Rust ArduPilot & PX4 (`#102/#331`) MAVLink 2.0 codec (`0` external deps, `#84` hard ban) & UDP SIL transport |
| `xvs-gnc/` | Standalone `#![no_std]` `#![forbid(unsafe_code)]` Pure-Rust geometric GNC (datum/baro guards, oblique homography, 4-DoF PnPL + 5 Hz EKF, horizon tiling; `< 1.3e-11` parity) |
| `docker/edge-infer/` | Headless Pure-Rust ONNX & MAVLink/GNC CLI (`--self-check`, `--mavlink-selftest`, `--sil-smoke`, `--eval-frames`, `--soak`, `--replay`), ARM64 OCI & Orin `build_trt_engines.sh` |
| `apps/studio/` | Native Tauri v2 + Three.js 3D workstation, G1000 cockpit, and live 6-model ONNX monitor |
| `xvs-core/`, `xvs-*`, `formal/` | Bare-metal `#![no_std]` safety kernel crates (`26/26` Kani CI) and TLA+ / Apalache formal specifications |
| `src/xvs/`, `scripts/xvs/`, `samples/` | Reference Python bridges, cross-language parity & compound SIL suites, real-video benchmarks, and sample frames |

## Documentation & Scope

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) &bull; [`docs/VERIFICATION.md`](docs/VERIFICATION.md) &bull; [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) &bull; [`docs/legal/`](docs/legal/)
- **Civil Research & Simulation Scope:** Evaluation binaries compile with `NON_FLIGHT_SIM_ONLY=1` and `ACTUATOR_AUTHORITY=false` — not certified by the FAA, EASA, or any civil aviation authority.

---

**Authorship & License:** Architected and authored by **Fahri Furkan Sağır** ([@fahrifurkansagir](https://github.com/fahrifurkansagir)) &bull; `Apache-2.0` ([`LICENSE`](LICENSE)) + mandatory §4(d) attribution ([`NOTICE`](NOTICE)) &bull; [`.github/CODEOWNERS`](.github/CODEOWNERS) &bull; [`SECURITY.md`](SECURITY.md) &bull; `SHA256SUMS.txt` on [Release `v1.1.3`](https://github.com/fahrifurkansagir/OpenXVS/releases/tag/v1.1.3).
