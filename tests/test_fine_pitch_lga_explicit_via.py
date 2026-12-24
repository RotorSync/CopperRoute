#!/usr/bin/env python3
"""Regression tests for fine-pitch BGA via/track ceiling false positives and
explicit --via-size/--via-drill respect.

Covers the real-world production bug report:
1. Perimeter-only LGA-14 (LSM6DS3TR-C, 0.5mm pitch, 14 perimeter pads, 0 interior
   balls) tripped fine_pitch_via_ceiling and forced 0.25/0.15mm vias across an
   entire 477-net board.
2. Perimeter-only LGA-24 with a 2x2 segmented exposed thermal pad (all pad "EP")
   must NOT trigger the BGA ceiling.
3. Genuine 2D interior-ball BGAs (6x6 0.5mm BGA) MUST still be detected accurately.
4. Explicit CLI --via-size / --via-drill MUST NOT be silently overridden by the
   fine-pitch via ceiling (matching fine_pitch_track_ceiling explicit --track-width).
5. Omitted --via-size MUST respect board .kicad_pro min_via_diameter constraints.
6. return_via_stitcher honors same_net_pad_clearance > 0.05 on same-net SMD pads.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))

from kicad_parser import Footprint, Pad, PCBData, BoardInfo, Segment, Via
from bga_fanout.grid import detect_true_bga_pitch
from list_nets import (
    fine_pitch_via_ceiling,
    fine_pitch_track_ceiling,
    tightest_true_bga_info,
)


def _write_minimal_pcb(path, fp_sexpr, extra_nets=20):
    nets = ['  (net 0 "")']
    for i in range(1, extra_nets + 1):
        nets.append('  (net %d "N%d")' % (i, i))
    content = (
        '(kicad_pcb (version 20240108) (generator pcbnew)\n'
        '  (general (thickness 1.6))\n'
        '  (layers\n'
        '    (0 "F.Cu" signal)\n'
        '    (1 "In1.Cu" signal)\n'
        '    (2 "In2.Cu" signal)\n'
        '    (31 "B.Cu" signal)\n'
        '    (44 "Edge.Cuts" user)\n'
        '  )\n'
        '  (setup (pad_to_mask_clearance 0))\n'
        + "\n".join(nets) + "\n"
        '  (gr_rect (start 0 0) (end 50 50) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts"))\n'
        + fp_sexpr + "\n"
        ')\n'
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _lga14_sexpr(ref="U6", fp_name="Package_LGA:Bosch_LGA-14_3x2.5mm_P0.5mm", cx=20.0, cy=20.0):
    """Exact LSM6DS3TR-C LGA-14 geometry: 14 perimeter SMD pads (4 top, 4 bot, 3 left, 3 right), 0.5mm pitch."""
    coords = []
    for i, dx in enumerate((-0.75, -0.25, 0.25, 0.75), start=1):
        coords.append((str(i), dx, -1.05, 0.25, 0.45))
    for i, dy in enumerate((-0.50, 0.0, 0.50), start=5):
        coords.append((str(i), 1.30, dy, 0.45, 0.25))
    for i, dx in enumerate((0.75, 0.25, -0.25, -0.75), start=8):
        coords.append((str(i), dx, 1.05, 0.25, 0.45))
    for i, dy in enumerate((0.50, 0.0, -0.50), start=12):
        coords.append((str(i), -1.30, dy, 0.45, 0.25))
    pads = []
    for idx, (pn, dx, dy, sx, sy) in enumerate(coords, start=1):
        pads.append(
            '    (pad "%s" smd rect (at %.3f %.3f) (size %.3f %.3f) '
            '(layers "F.Cu" "F.Paste" "F.Mask") (net %d "N%d"))'
            % (pn, dx, dy, sx, sy, idx, idx)
        )
    return (
        '  (footprint "%s" (layer "F.Cu") (at %.3f %.3f)\n'
        '    (fp_text reference "%s" (at 0 -2.5) (layer "F.SilkS"))\n'
        % (fp_name, cx, cy, ref)
        + "\n".join(pads) + "\n  )"
    )


def _lga24_segmented_ep_sexpr(ref="U7", fp_name="Sensor:LGA-24_4x4mm_P0.5mm", cx=20.0, cy=20.0):
    """Perimeter LGA-24 (6 per side, 0.5mm pitch) + 2x2 segmented exposed thermal pad all numbered EP."""
    pads = []
    pid = 1
    for i in range(6):
        c = -1.25 + i * 0.5
        for dx, dy, sx, sy in (
            (c, -1.75, 0.25, 0.45),
            (c, 1.75, 0.25, 0.45),
            (-1.75, c, 0.45, 0.25),
            (1.75, c, 0.45, 0.25),
        ):
            pads.append(
                '    (pad "%d" smd rect (at %.3f %.3f) (size %.3f %.3f) '
                '(layers "F.Cu" "F.Paste" "F.Mask") (net %d "N%d"))'
                % (pid, dx, dy, sx, sy, pid, pid)
            )
            pid += 1
    for dx in (-0.35, 0.35):
        for dy in (-0.35, 0.35):
            pads.append(
                '    (pad "EP" smd rect (at %.3f %.3f) (size 0.35 0.35) '
                '(layers "F.Cu" "F.Paste" "F.Mask") (net 1 "N1"))'
                % (dx, dy)
            )
    return (
        '  (footprint "%s" (layer "F.Cu") (at %.3f %.3f)\n'
        '    (fp_text reference "%s" (at 0 -3) (layer "F.SilkS"))\n'
        % (fp_name, cx, cy, ref)
        + "\n".join(pads) + "\n  )"
    )


def _true_bga_6x6_sexpr(ref="U1", fp_name="Package_BGA:BGA-36_P0.5mm", pitch=0.5, cx=20.0, cy=20.0):
    """Genuine 6x6 0.5mm pitch BGA (36 balls, 16 interior balls with unique ball numbers)."""
    pads = []
    rows = "ABCDEF"
    nid = 1
    for r in range(6):
        for c in range(6):
            dx = (c - 2.5) * pitch
            dy = (r - 2.5) * pitch
            pn = "%s%d" % (rows[r], c + 1)
            n_use = ((nid - 1) % 18) + 1
            pads.append(
                '    (pad "%s" smd circle (at %.3f %.3f) (size 0.28 0.28) '
                '(layers "F.Cu" "F.Paste" "F.Mask") (net %d "N%d"))'
                % (pn, dx, dy, n_use, n_use)
            )
            nid += 1
    return (
        '  (footprint "%s" (layer "F.Cu") (at %.3f %.3f)\n'
        '    (fp_text reference "%s" (at 0 -3) (layer "F.SilkS"))\n'
        % (fp_name, cx, cy, ref)
        + "\n".join(pads) + "\n  )"
    )


class TestFinePitchLgaAndExplicitVia(unittest.TestCase):
    def test_lga14_lsm6ds3trc_does_not_trip_via_or_track_ceiling(self):
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "lga14.kicad_pcb")
            _write_minimal_pcb(pcb, _lga14_sexpr())
            self.assertIsNone(tightest_true_bga_info(pcb))
            self.assertIsNone(fine_pitch_via_ceiling(pcb, 0.2, 0.127, 0.25))
            self.assertIsNone(fine_pitch_track_ceiling(pcb, 0.127, 0.0889))

    def test_lga24_with_segmented_ep_does_not_trip_bga_detector(self):
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "lga24.kicad_pcb")
            _write_minimal_pcb(pcb, _lga24_segmented_ep_sexpr(), extra_nets=30)
            from kicad_parser import parse_kicad_pcb
            parsed = parse_kicad_pcb(pcb)
            self.assertIsNone(detect_true_bga_pitch(parsed.footprints["U7"]))
            self.assertIsNone(tightest_true_bga_info(pcb))
            self.assertIsNone(fine_pitch_via_ceiling(pcb, 0.2, 0.127, 0.25))
            self.assertIsNone(fine_pitch_track_ceiling(pcb, 0.127, 0.0889))

    def test_true_6x6_bga_still_detected_with_ref_and_pitch(self):
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "bga36.kicad_pcb")
            _write_minimal_pcb(pcb, _true_bga_6x6_sexpr(ref="U10", pitch=0.5))
            info = tightest_true_bga_info(pcb)
            self.assertIsNotNone(info)
            pitch, ball, ref, _ = info
            self.assertAlmostEqual(pitch, 0.5, places=4)
            self.assertAlmostEqual(ball, 0.28, places=4)
            self.assertEqual(ref, "U10")
            self.assertAlmostEqual(fine_pitch_via_ceiling(pcb, 0.15, 0.09, 0.25), 0.25, places=4)
            self.assertAlmostEqual(fine_pitch_track_ceiling(pcb, 0.09, 0.0889), 0.0889, places=4)

    def test_cli_explicit_via_size_not_overridden_even_with_real_bga(self):
        """Explicit --via-size 0.45 --via-drill 0.25 must NEVER be clobbered to 0.25/0.15."""
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "bga_cli.kicad_pcb")
            out = os.path.join(td, "out.kicad_pcb")
            _write_minimal_pcb(pcb, _true_bga_6x6_sexpr(ref="U10", pitch=0.5))
            cmd = [
                sys.executable, os.path.join(ROOT, "py_router", "route.py"),
                pcb, out,
                "--via-size", "0.45", "--via-drill", "0.25",
                "--track-width", "0.15", "--clearance", "0.127",
                "--nets", "NONEXISTENT_NET_XYZ",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            combined = proc.stdout + "\n" + proc.stderr
            self.assertIn("keeping explicit --via-size/--via-drill", combined, combined)
            self.assertIn("U10 (0.5mm BGA)", combined, combined)
            self.assertNotIn("cannot thread", combined, combined)

    def test_cli_omitted_via_respects_board_min_via_diameter(self):
        """Even with --via-size omitted, a .kicad_pro min_via_diameter=0.45 must block 0.25 clamp."""
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "bga_minvia.kicad_pcb")
            pro = os.path.join(td, "bga_minvia.kicad_pro")
            out = os.path.join(td, "out.kicad_pcb")
            _write_minimal_pcb(pcb, _true_bga_6x6_sexpr(ref="U10", pitch=0.5))
            with open(pro, "w", encoding="utf-8") as f:
                json.dump({
                    "board": {
                        "design_settings": {
                            "rules": {
                                "min_via_diameter": 0.45,
                                "min_via_drill": 0.25,
                            }
                        }
                    },
                    "net_settings": {
                        "classes": [
                            {"name": "Default", "clearance": 0.127, "track_width": 0.15}
                        ]
                    },
                }, f)
            cmd = [
                sys.executable, os.path.join(ROOT, "py_router", "route.py"),
                pcb, out, "--nets", "NONEXISTENT_NET_XYZ",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            combined = proc.stdout + "\n" + proc.stderr
            self.assertIn("keeping the declared via", combined, combined)
            self.assertIn("min_via_diameter", combined, combined)
            self.assertNotIn("cannot thread", combined, combined)

    def test_return_via_stitcher_respects_large_same_net_pad_clearance(self):
        """When same_net_pad_clearance > 0.05 is set, stitch_return_vias must stay clear of same-net SMD pads."""
        from routing_config import GridRouteConfig
        from return_via_stitcher import stitch_return_vias

        gnd_pad = Pad(
            global_x=10.0, global_y=10.0, local_x=0.0, local_y=0.0,
            size_x=0.6, size_y=0.6, shape="rect", layers=["F.Cu"],
            net_id=1, net_name="GND", drill=0.0, pad_number="1", component_ref="C1",
        )
        fp = Footprint(reference="C1", footprint_name="C_0402", x=10.0, y=10.0,
                       rotation=0.0, layer="F.Cu", pads=[gnd_pad])
        from kicad_parser import Net
        pcb = PCBData(
            board_info=BoardInfo(
                layers={"F.Cu": 0, "In1.Cu": 1, "In2.Cu": 2, "B.Cu": 31},
                copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                board_bounds=(0.0, 0.0, 30.0, 30.0),
            ),
            nets={1: Net(1, "GND"), 2: Net(2, "SIG")}, footprints={"C1": fp},
            pads_by_net={1: [gnd_pad]},
            segments=[
                Segment(5.0, 10.0, 10.0, 10.0, 0.2, "F.Cu", 1),
                Segment(10.0, 10.0, 15.0, 10.0, 0.2, "In1.Cu", 1),
                Segment(10.0, 11.2, 14.0, 11.2, 0.15, "F.Cu", 2),
                Segment(10.0, 11.2, 6.0, 11.2, 0.15, "B.Cu", 2),
            ],
            vias=[Via(10.0, 11.2, 0.45, 0.25, ["F.Cu", "B.Cu"], 2)],
            zones=[],
        )
        cfg = GridRouteConfig(
            track_width=0.15, clearance=0.15, via_size=0.45, via_drill=0.25,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            same_net_pad_clearance=0.40,
        )
        stitch_return_vias(pcb, cfg, [], enabled=True)
        gnd_vias = [v for v in pcb.vias if v.net_id == 1]
        self.assertGreater(len(gnd_vias), 0, "expected at least one GND stitch via")
        for v in gnd_vias:
            dx = max(0.0, abs(v.x - 10.0) - 0.30)
            dy = max(0.0, abs(v.y - 10.0) - 0.30)
            self.assertGreaterEqual((dx * dx + dy * dy) ** 0.5, 0.225 + 0.40 - 1e-6)


    def test_cli_omitted_via_still_auto_scales_on_unconstrained_real_bga(self):
        """When --via-size is omitted and no .kicad_pro via floor exists, a genuine 0.5mm BGA still auto-scales."""
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "bga_auto.kicad_pcb")
            out = os.path.join(td, "out.kicad_pcb")
            _write_minimal_pcb(pcb, _true_bga_6x6_sexpr(ref="U10", pitch=0.5))
            cmd = [
                sys.executable, os.path.join(ROOT, "py_router", "route.py"),
                pcb, out, "--nets", "NONEXISTENT_NET_XYZ",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            combined = proc.stdout + "\n" + proc.stderr
            self.assertIn("U10 (0.5mm BGA)", combined, combined)
            self.assertIn("cannot thread U10 (0.5mm BGA)", combined, combined)

    def test_cli_lga14_never_triggers_ceiling_even_with_omitted_via(self):
        """Perimeter-only LGA-14 must NOT trigger fine-pitch via ceiling whether --via-size is given or omitted."""
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "lga14_cli.kicad_pcb")
            out = os.path.join(td, "out.kicad_pcb")
            _write_minimal_pcb(pcb, _lga14_sexpr(ref="U6"))
            cmd = [
                sys.executable, os.path.join(ROOT, "py_router", "route.py"),
                pcb, out, "--via-size", "0.45", "--via-drill", "0.25",
                "--nets", "NONEXISTENT_NET_XYZ",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            combined = proc.stdout + "\n" + proc.stderr
            self.assertNotIn("Fine-pitch via ceiling", combined, combined)
            self.assertNotIn("Fine-pitch track ceiling", combined, combined)


if __name__ == "__main__":
    unittest.main()
