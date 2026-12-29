<p align="center">
  <img src="kicad_routing_plugin/icon_512.png" alt="CopperRoute" width="180">
</p>

<h1 align="center">CopperRoute</h1>

<p align="center">
  <strong>High-speed, Rust-accelerated PCB autorouter for KiCad 9 and KiCad 10.</strong><br>
  Available as a scriptable <strong>Command-Line Interface</strong> and a <strong>KiCad ActionPlugin GUI</strong>.
</p>

<p align="center">
  <em>Originally forked from <a href="https://github.com/drandyhaas/KiCadRoutingTools">KiCadRoutingTools</a> by Dr. Andy Haas · MIT Licensed · See <a href="#acknowledgments">Acknowledgments</a></em>
</p>

<p align="center">
  <img src="docs/routed_all.png" alt="Routed multi-layer PCB example" width="380">
  <img src="docs/routed_kit.png" alt="Routed dense PCB example" width="380">
</p>

---

## Highlights & Benchmarks

CopperRoute is built for production-grade, DRC-clean routing on dense 2-layer and multi-layer KiCad boards, backed by a native Rust routing engine and automated verification against KiCad 10.0.8 DRC.

| Suite | Result | Key Metrics |
|-------|--------|-------------|
| **Unseen held-out `newdrcb` corpus** (123 real-world boards) | **123 / 123 (100.0%) clean pass** | `0` timeouts · `0` KiCad DRC violations · `0` unconnected items · **`4.91×` faster** than baseline · **-124 fewer vias** |
| **Hard-board suite** (`rp2350_eensy`, `glasgow_4L`, `coldfire_4L`, `interf_u_plane`) | **4 / 4 (100%) clean pass** | `0` unconnected items across dense 4-layer and mixed-signal boards |
| **A/B quality benchmark** (`bench_ab.py`, 7 boards) | **7 / 7 pass** | `112.2s` total · `614` vias · Mean Q `77.15` · `283.8` bends/m |

### Key Capabilities

- **Rust-Accelerated Core** — Native Rust octilinear (`0°/45°/90°`) A\* pathfinding, Rust connectivity analysis, under-pad BGA A\* escape, vectorized `ZoneFillModel` (`fill_kernels.rs`), and fast DRC, beautify, and via-reduction kernels.
- **Pro-PCB Routing & Hygiene** — Progressive rip-up and reroute, MPS crossing-aware net ordering, tight via economy, `(free yes)` protection on stitched return vias, geometric true-BGA pitch detection (avoiding perimeter-only LGA/QFN false positives and respecting explicit `--via-size`/`--via-drill`), same-net SMD pad clearance, and automatic orphan-stub/cycle cleanup.
- **Differential Pairs & Signal Integrity** — Pose-based differential pair A\* with polarity swap, GND return vias, microstrip/stripline impedance calculation, trombone length/time matching, bus routing, and user-layer guide corridors / keepout polygons.
- **Power Planes & Automatic Finalize** — Pour-first plane workflow (`route_planes.py` → `route.py`) with shared/split plane layers, automatic in-run plane pad welding, disconnected-region repair, and KiCad-oracle completion checks.
- **Fanout, Placement & Verification** — BGA/QFN escape fanout, decoupling-cap clearance repair, placement optimization, standalone DRC/connectivity/hygiene/pad checkers, and optional AI workflow skills.

---

## Quick Start

### 1. Clone and Build

CopperRoute requires **Python 3.9+** and a **Rust toolchain** ([rustup.rs](https://rustup.rs/)) to compile the native `rust_router` module:

```bash
git clone https://github.com/RotorSync/CopperRoute.git
cd CopperRoute
pip install -r requirements.txt
python build_router.py --from-source
```

### 2. Route a Board (CLI)

For boards with power/ground planes, pour the planes first, fan out fine-pitch packages, route differential pairs, and finish with a single `route.py` pass over all nets (plane nets included — `route.py` welds plane pads and runs in-run plane finalize automatically):

```bash
# 1. Pour power/ground planes
python py_router/route_planes.py my_board.kicad_pcb poured.kicad_pcb --nets GND --plane-layers B.Cu

# 2. Fan out a BGA and tidy nearby decoupling caps (if present)
python py_router/bga_fanout.py poured.kicad_pcb -c U1 -o fanned.kicad_pcb --clearance 0.1
python py_placer/place_fanout_clearance.py fanned.kicad_pcb capclean.kicad_pcb --clearance 0.1

# 3. Route differential pairs (if present)
python py_router/route_diff.py capclean.kicad_pcb -o diffed.kicad_pcb --nets "*_P" "*_N"

# 4. Route all remaining nets (including plane nets with wider power widths)
python py_router/route.py diffed.kicad_pcb routed.kicad_pcb --nets "*" \
  --power-nets GND --power-nets-widths 0.3
```

Common single-command examples:

```bash
# Route all nets (writes input_routed.kicad_pcb by default)
python py_router/route.py my_board.kicad_pcb

# Route in place with explicit track/via geometry
python py_router/route.py my_board.kicad_pcb --overwrite \
  --track-width 0.15 --clearance 0.15 --via-size 0.45 --via-drill 0.25

# Route with wildcard patterns and exclusions (! removes matching nets)
python py_router/route.py my_board.kicad_pcb routed.kicad_pcb --nets "Net-(U1-*)" "!GND"

# Route all signal nets on a single component (or optimize placement first)
python py_router/route.py my_board.kicad_pcb routed.kicad_pcb --component U1
python py_placer/place_optimize.py my_board.kicad_pcb --max-displacement 3

# Pour multiple power/ground planes across inner layers
python py_router/route_planes.py my_board.kicad_pcb poured.kicad_pcb   --nets GND +3.3V --plane-layers In1.Cu In2.Cu

# Preview a route or render a placement delta without modifying the board
python py_router/route.py my_board.kicad_pcb routed.kicad_pcb --preview --preview-png preview.png
python py_tools/render_placement.py placed.kicad_pcb --before seed.kicad_pcb -o delta.png
```

### 3. Verify Results

```bash
# Built-in DRC, connectivity, hygiene, and pad checks
python py_router/check_drc.py routed.kicad_pcb
python py_router/check_connected.py routed.kicad_pcb
python py_router/check_weird.py routed.kicad_pcb
python py_router/check_pads.py routed.kicad_pcb

# Cross-check with KiCad CLI DRC (refill zones first for accurate plane grading)
kicad-cli pcb drc --refill-zones --format json -o drc.json routed.kicad_pcb

# Write filled zone polygons into the board for delivery/gerbers
python py_tools/fill_for_delivery.py routed.kicad_pcb -o delivered.kicad_pcb
```

### 4. KiCad Plugin GUI (Optional)

Install CopperRoute directly into KiCad 9 or KiCad 10 from your local checkout:

```bash
# Copy plugin into KiCad's 3rdparty plugins directory
python install_plugin.py

# Or symlink for active development
python install_plugin.py --symlink

# Uninstall
python install_plugin.py --uninstall
```

Open a PCB in Pcbnew and launch **Tools → External Plugins → KiCadRoutingTools** *(plugin menu entry retains compatibility with existing KiCad plugin settings)*.

<p align="center">
  <img src="kicad_routing_plugin/gui.png" alt="CopperRoute KiCad Plugin GUI" width="600">
</p>

The plugin provides tabs for **Route**, **Advanced options**, **Differential**, **Fanout**, **Planes**, **AI** (optional headless Claude Code / opencode workflow planning), and **Log**, with settings persistence across sessions.

---

## Command-Line Reference

Run any script with `--help` for its full flag list, or see **[docs/configuration.md](docs/configuration.md)** for the complete option reference.

| Tool | Purpose |
|------|---------|
| `py_router/route.py` | Single-ended multi-layer router with automatic in-run plane finalize |
| `py_router/route_diff.py` | Pose-based differential-pair router (polarity swap, GND return vias) |
| `py_router/route_planes.py` | Power/ground plane pour creation and multi-net split planes |
| `py_router/repair_planes.py` | Standalone disconnected plane-region repair (for hand-edited boards) |
| `py_router/bga_fanout.py` | BGA channel and under-pad escape fanout |
| `py_router/qfn_fanout.py` | QFN/QFP perimeter escape fanout |
| `py_placer/place_optimize.py` | Placement optimization for routability (`--suggest-locks` for advice only) |
| `py_placer/place_fanout_clearance.py` | Nudge decoupling caps clear of fanout vias |
| `py_router/check_drc.py` | Clearance, short, drill, and geometry DRC checker |
| `py_router/check_connected.py` | Net connectivity and T-junction checker |
| `py_router/check_weird.py` | Copper hygiene checker (dangling stubs, soft joints, redundant loops) |
| `py_router/check_pads.py` | Footprint pad-geometry overlap sanity checker |
| `py_tools/check_orphan_stubs.py` | Dead-end orphan stub detector |
| `py_tools/check_orthonormal.py` | Long non-orthonormal track detector |
| `py_tools/fill_for_delivery.py` | Populate zone fills into a routed `.kicad_pcb` for delivery |
| `py_tools/render_placement.py` | Render placement deltas and zoomed block views to PNG |

### Parallelism & Exact-Fill Reliability

CopperRoute enables **parallel dual-frontier A\*** by default (`up to 2 Rust threads`, releasing the Python GIL while advancing forward and backward A\* frontiers concurrently during bidirectional search phases):

| Flag / Environment Variable | Default | Description |
|-----------------------------|---------|-------------|
| `--parallel` / `--no-parallel` | enabled | Explicitly enable or disable parallel dual-frontier A\* (overrides `KICAD_PARALLEL_FRONTIERS`) |
| `--workers N` | `2` | Thread limit for parallel dual-frontier A\* (`1` runs single-threaded; values `> 2` currently cap at `2`) |
| `KICAD_PARALLEL_FRONTIERS` | `1` (on) | Set `0` to run dual-frontier A\* single-threaded |
| `KICAD_INTERLEAVE_FRONTIERS` | `1` (on) | Set `0` to disable geometric checkpoint interleaving between forward/backward frontiers |
| `--strict-exact-fill` | off | Abort instead of falling back to zone outlines if KiCad's headless zone refill still fails after retries (`KICAD_EXACT_FILL_RETRIES`, default `2` retries = 3 attempts) |

`route.py` prints the resolved threading mode at startup (e.g. `Parallel dual-frontier A*: enabled (default; up to 2 threads)`). Note that parallelism currently covers the two opposite frontiers of a single bidirectional A\* search (up to 2 cores); broader multi-net parallel routing is future work, while single-core Rust/cache optimizations drive the main wall-time reductions on dense boards.

### Net Pattern Syntax

All `--nets` flags accept `fnmatch` wildcards and `!` exclusions (evaluated in order; `unconnected-*` nets are automatically skipped):

| Pattern | Matches |
|---------|---------|
| `*` | All routable nets |
| `*DATA*` | Nets containing `DATA` |
| `/*` | Hierarchical nets starting with `/` |
| `!GND` | Exclude `GND` |
| `"*" "!GND" "!VCC"` | All nets except `GND` and `VCC` |

---

## Documentation

| Guide | Topic |
|-------|-------|
| [Configuration](docs/configuration.md) | Complete CLI flags, defaults, and `GridRouteConfig` parameters |
| [Routing Architecture](docs/routing-architecture.md) | Module layout, obstacle maps, and A\* engine internals |
| [Rust Router](rust_router/README.md) | Building and developing the native Rust core |
| [Python API](docs/python-api.md) | Using CopperRoute modules programmatically |
| [Differential Pairs](docs/differential-pairs.md) | P/N pairing, polarity swaps, impedance, and GND return vias |
| [Plane Routing](docs/route-plane.md) | Power/ground planes, split layers, and region repair |
| [Power Nets](docs/power-nets.md) | Wider power-net routing and automatic neck-down |
| [Net Ordering](docs/net-ordering.md) | MPS crossing-aware ordering and inside-out strategies |
| [Rip-Up & Reroute](docs/rip-up-reroute.md) | Blocker analysis and progressive escalation |
| [Length & Time Matching](docs/length-matching.md) | Trombone meanders, via barrels, and propagation delay |
| [Bus Routing](docs/bus-routing.md) | Bus detection, middle-out ordering, and neighbor attraction |
| [BGA Fanout](py_router/bga_fanout/README.md) · [QFN Fanout](py_router/qfn_fanout/README.md) | Escape routing generators |
| [Placement Optimization](docs/placement-optimization.md) · [Placement Internals](py_placer/placement/README.md) | Pre-route placement refinement |
| [Utilities](docs/utilities.md) | Verification checkers, renders, and helper scripts |
| [AI Skills](docs/claude-skills.md) | Optional Claude Code / opencode routing workflows |
| [Tests & Benchmarks](tests/README.md) | Unit, integration, and real-world stress test suites |

---

## Repository Structure

```text
CopperRoute/
├── rust_router/            # Native Rust A*, connectivity, under-pad & zone-fill kernels
├── py_router/              # Routing engine, fanout packages, DRC/connectivity checkers & CLIs
├── py_placer/              # Placement optimization and decoupling-cap clearance tools
├── py_tools/               # Diagnostics, delivery fill, orphan-stub & placement render tools
├── kicad_routing_plugin/   # KiCad 9 & 10 ActionPlugin GUI
├── docs/                   # Architecture, configuration, and feature guides
├── tests/                  # Fast unit/regression tests, integration tests & stress harness
├── kicad_files/            # Example and test boards
├── build_router.py         # Rust router build script
└── install_plugin.py       # KiCad ActionPlugin installer
```

---

## Requirements & Limitations

**Requirements**
- Python **3.9+** (`abi3-py39` native module)
- `numpy>=1.22`, `scipy`, `shapely` (installed via `pip install -r requirements.txt`)
- Rust & Cargo (to build `rust_router` with `python build_router.py --from-source`)
- KiCad **9** or **10** (optional; needed for the GUI plugin and `kicad-cli pcb drc` cross-checks)

**Current Limitations**
- No push-and-shove (routes around existing copper rather than shoving it)
- No blind or buried vias
- No coarse global topology planner ahead of detailed grid routing
- No region-specific design-rule overrides

---

## Contributing

Bug reports on real-world boards are the fastest way to make CopperRoute better. If a board fails to route cleanly or triggers a KiCad DRC error, open an issue with the board (or a minimal reproducer), the command you ran, and the output of `check_drc.py` / `check_connected.py`. Pull requests are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Acknowledgments

**CopperRoute** (`RotorSync/CopperRoute`) is an independent fork of **[KiCadRoutingTools](https://github.com/drandyhaas/KiCadRoutingTools)**, created and led by **Dr. Andy Haas ([@drandyhaas](https://github.com/drandyhaas))**.

We are deeply grateful to **Dr. Andy Haas**, core contributor **Rob Boerman ([@edgehero](https://github.com/edgehero))**, and all **36 upstream contributors** who architected, built, tested, and open-sourced the foundation that CopperRoute stands on. Full upstream git history is preserved in this repository.

See **[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md)** for the full upstream contributor roster and links to the original upstream project.

---

## License

MIT License — `Copyright (c) 2026 drandyhaas` and `Copyright (c) 2026 RotorSync`. See **[LICENSE](LICENSE)** for the full text.
