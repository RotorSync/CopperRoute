"""Wave 51 tests: Pro-PCB silkscreen organizer quality, collision, and Codex audit regressions."""
import json
import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ("py_router", "py_placer", "py_tools"):
    p = os.path.join(ROOT, d)
    if p not in sys.path:
        sys.path.insert(0, p)

from kicad_parser import BoardInfo, Footprint, PCBData, RefLabel, Via, parse_kicad_pcb
from placement.labels import (
    LabelConfig,
    LabelResult,
    _text_world_rect,
    _via_side_protected,
    beautify_labels,
    label_box,
    label_world_rect,
)
from placement.legality import rect_gap
from placement.writer import write_label_output

KICAD_FILES = os.path.join(ROOT, "kicad_files")


def _write_temp_pcb(body: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".kicad_pcb")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(body)
    return path


def _fp_block(ref, x, y, *, layer="F.Cu", ref_layer="F.SilkS", ref_at=(0.0, 0.0),
              crtyd=0.8, pad_size=0.5, extra=""):
    return (
        f'\t(footprint "test:FP"\n'
        f'\t\t(layer "{layer}")\n'
        f'\t\t(uuid "fp-{ref}")\n'
        f'\t\t(at {x} {y})\n'
        f'\t\t(property "Reference" "{ref}"\n'
        f'\t\t\t(at {ref_at[0]} {ref_at[1]})\n'
        f'\t\t\t(layer "{ref_layer}")\n'
        f'\t\t\t(uuid "ref-{ref}")\n'
        f'\t\t\t(effects (font (size 1 1) (thickness 0.15)))\n'
        f'\t\t)\n'
        f'\t\t(fp_rect (start -{crtyd} -{crtyd}) (end {crtyd} {crtyd})\n'
        f'\t\t\t(stroke (width 0.05) (type default)) (layer "F.CrtYd") (uuid "c-{ref}"))\n'
        f'\t\t(pad "1" smd rect (at 0 0) (size {pad_size} {pad_size}) (layers "{layer}") (uuid "p-{ref}"))\n'
        f'{extra}\t)\n'
    )


def _wrap_pcb(w, h, inner):
    return (
        f'(kicad_pcb\n'
        f'\t(version 20241229)\n'
        f'\t(net 0 "")\n'
        f'\t(gr_rect (start 0 0) (end {w} {h}) (layer "Edge.Cuts") (uuid "edge-1"))\n'
        f'{inner})\n'
    )


class TestWave51SilkscreenOrganizer(unittest.TestCase):
    def test_unchanged_label_never_disappears_from_collision_model(self):
        # R2 is completely surrounded by pads so it MUST stay unchanged, and its
        # original Reference sits right above R1's preferred 'above' anchor (10, 4.5)!
        # Without live seeding, R1 would land directly on R2's unchanged center!
        blockers = []
        for idx, (bx, by) in enumerate([
            (-1.2, 0.0), (1.2, 0.0), (0.0, -1.2), (0.0, 1.2),
            (-1.2, -1.2), (1.2, -1.2), (-1.2, 1.2), (1.2, 1.2),
        ]):
            blockers.append(
                f'\t\t(pad "b{idx}" smd rect (at {bx} {by}) (size 1.0 1.0) (layers "F.Cu") (uuid "pb-{idx}"))'
            )
        # R1 at (10, 6.2), crtyd 0.6 -> preferred 'above' center is (10, 6.2 - 0.6 - 0.2 - 0.625) = (10, 4.775)
        # R2 at (10, 15.0) with its Reference at local (0, -10.225) -> world (10, 4.775) — EXACT collision!
        inner = (
            _fp_block("R1", 10.0, 6.2, ref_at=(0.0, 2.0), crtyd=0.6)
            + _fp_block("R2", 10.0, 15.0, ref_at=(0.0, -10.225), crtyd=0.6,
                        extra="\n".join(blockers) + "\n")
        )
        path = _write_temp_pcb(_wrap_pcb(25, 25, inner))
        try:
            pcb = parse_kicad_pcb(path)
            cfg = LabelConfig(max_distance=0.5, board_edge_clearance=0.2)
            out = beautify_labels(pcb, path, cfg)
        finally:
            os.unlink(path)
        by_ref = {r.reference: r for r in out["results"]}
        self.assertEqual(by_ref["R2"].action, "unchanged")
        self.assertTrue(by_ref["R1"].changed)
        self.assertEqual(out["summary"]["audit_new_label_overlaps"], 0)
        r1 = by_ref["R1"]
        w1, h1 = label_box("R1", r1.size, r1.thickness)
        if r1.world_angle == 90.0:
            w1, h1 = h1, w1
        rect1 = (r1.world_x - w1 / 2, r1.world_y - h1 / 2,
                 r1.world_x + w1 / 2, r1.world_y + h1 / 2)
        rect2 = label_world_rect(pcb.footprints["R2"], pcb.footprints["R2"].ref_label)
        self.assertGreaterEqual(rect_gap(rect1, rect2), cfg.label_clearance - 1e-6)

    def test_zero_clearance_still_blocks_pad_and_label_overlaps(self):
        # Codex HIGH #1 reproducer: label_clearance=0 and silk_pad_clearance=0
        # must still reject true overlaps (rect_gap < -EPS)!
        extra_pad = '\t\t(pad "blk" smd rect (at 0 -1.4) (size 1.6 1.0) (layers "F.Cu") (uuid "p-blk"))\n'
        inner = (
            _fp_block("R1", 10.0, 10.0, ref_at=(0.0, 0.0), crtyd=0.6, extra=extra_pad)
            + _fp_block("R2", 10.0, 15.0, ref_at=(0.0, -3.6), crtyd=0.6)  # sits at (10, 11.4), right below R1
        )
        path = _write_temp_pcb(_wrap_pcb(25, 25, inner))
        try:
            pcb = parse_kicad_pcb(path)
            cfg = LabelConfig(label_clearance=0.0, silk_pad_clearance=0.0,
                              board_edge_clearance=0.2, refs=["R1"])
            out = beautify_labels(pcb, path, cfg)
        finally:
            os.unlink(path)
        (r1,) = [r for r in out["results"] if r.reference == "R1"]
        self.assertTrue(r1.changed)
        self.assertEqual(out["summary"]["audit_new_label_overlaps"], 0)
        self.assertEqual(out["summary"]["audit_pad_overlaps"], 0)
        w1, h1 = label_box("R1", r1.size, r1.thickness)
        if r1.world_angle == 90.0:
            w1, h1 = h1, w1
        rect1 = (r1.world_x - w1 / 2, r1.world_y - h1 / 2,
                 r1.world_x + w1 / 2, r1.world_y + h1 / 2)
        pad_blk = (10.0 - 0.8, 8.6 - 0.5, 10.0 + 0.8, 8.6 + 0.5)
        rect2 = label_world_rect(pcb.footprints["R2"], pcb.footprints["R2"].ref_label)
        self.assertGreaterEqual(rect_gap(rect1, pad_blk), -1e-6)
        self.assertGreaterEqual(rect_gap(rect1, rect2), -1e-6)

    def test_audit_overlap_count_not_double_counted(self):
        # Codex MEDIUM #7: two coincident out-of-scope labels must count as 1 overlap, not 4!
        inner = (
            _fp_block("R1", 10.0, 10.0, ref_at=(0.0, 0.0), crtyd=0.6)
            + _fp_block("R2", 10.0, 10.0, ref_at=(0.0, 0.0), crtyd=0.6)
        )
        path = _write_temp_pcb(_wrap_pcb(25, 25, inner))
        try:
            pcb = parse_kicad_pcb(path)
            out = beautify_labels(pcb, path, LabelConfig(refs=["NO_SUCH_*"]))
        finally:
            os.unlink(path)
        self.assertEqual(out["summary"]["audit_label_overlaps"], 1)
        self.assertEqual(out["summary"]["audit_new_label_overlaps"], 0)

    def test_non_silk_layers_skipped_by_default_and_on_glasgow(self):
        inner = _fp_block("J1", 10.0, 10.0, ref_layer="F.Fab") + _fp_block("R1", 18.0, 10.0, ref_layer="F.SilkS")
        path = _write_temp_pcb(_wrap_pcb(30, 20, inner))
        try:
            pcb = parse_kicad_pcb(path)
            out = beautify_labels(pcb, path, LabelConfig(board_edge_clearance=0.2))
            by_ref = {r.reference: r for r in out["results"]}
            self.assertEqual(by_ref["J1"].action, "skipped_non_silk")
            self.assertTrue(by_ref["R1"].changed)
            self.assertEqual(out["summary"]["skipped_non_silk"], 1)
            out_all = beautify_labels(pcb, path, LabelConfig(
                board_edge_clearance=0.2, silk_layers_only=False))
            self.assertTrue({r.reference: r for r in out_all["results"]}["J1"].changed)
        finally:
            os.unlink(path)

        glasgow = os.path.join(KICAD_FILES, "glasgow_revC.kicad_pcb")
        pcb_g = parse_kicad_pcb(glasgow)
        out_g = beautify_labels(pcb_g, glasgow, LabelConfig())
        changed_non_silk = [r for r in out_g["results"]
                            if r.changed and r.old.get("layer") not in ("F.SilkS", "B.SilkS")]
        self.assertEqual(changed_non_silk, [])
        self.assertGreaterEqual(out_g["summary"]["skipped_non_silk"], 2)

    def test_exposed_vs_tented_via_inheritance(self):
        # Codex MEDIUM #10: per-side inheritance, whole-via (capping yes), filling alone
        board_setup = {"tenting": "(front yes) (back yes)", "capping": "no", "filling": "no"}
        v_front_no = Via(x=0, y=0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1,
                         tenting_attrs={"tenting": "(front no)"})
        self.assertFalse(_via_side_protected(v_front_no, board_setup, "F"))
        self.assertTrue(_via_side_protected(v_front_no, board_setup, "B"))  # inherits back yes!

        v_cap = Via(x=0, y=0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1,
                    tenting_attrs={"tenting": "(front no) (back no)", "capping": "yes"})
        self.assertTrue(_via_side_protected(v_cap, {}, "F"))
        self.assertTrue(_via_side_protected(v_cap, {}, "B"))

        v_fill_only = Via(x=0, y=0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1,
                          tenting_attrs={"tenting": "(front no) (back no)", "filling": "yes"})
        self.assertFalse(_via_side_protected(v_fill_only, {}, "F"))

        # End-to-end exposed via above R1 forces R1 away
        inner = _fp_block("R1", 10.0, 10.0, crtyd=0.8)
        via_exposed = '\t(via (at 10.0 8.4) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu") (net 0) (tenting (front no) (back no)) (uuid "v1"))\n'
        path = _write_temp_pcb(_wrap_pcb(25, 25, inner + via_exposed))
        try:
            pcb = parse_kicad_pcb(path)
            cfg = LabelConfig(board_edge_clearance=0.2)
            out = beautify_labels(pcb, path, cfg)
        finally:
            os.unlink(path)
        (res,) = out["results"]
        self.assertTrue(res.changed)
        self.assertEqual(out["summary"]["audit_exposed_via_overlaps"], 0)
        w, h = label_box("R1", res.size, res.thickness)
        if res.world_angle == 90.0:
            w, h = h, w
        rect = (res.world_x - w / 2, res.world_y - h / 2,
                res.world_x + w / 2, res.world_y + h / 2)
        dx = max(rect[0] - 10.0, 0.0, 10.0 - rect[2])
        dy = max(rect[1] - 8.4, 0.0, 8.4 - rect[3])
        self.assertGreaterEqual(math.hypot(dx, dy) - 0.4, cfg.silk_pad_clearance - 1e-6)

    def test_silk_artwork_hide_no_quoted_text_and_gr_text_180(self):
        # Codex HIGH #3 & HIGH #4:
        # 1. Value with `(hide no)` and literal `"do not hide me"` must remain visible & avoided!
        # 2. Board `gr_text` at 180 deg with `(justify left top)` extends LEFT and UPWARD (keep_upright=False).
        r_gr = _text_world_rect(10.0, 10.0, 180.0, "ABC", 1.0, 1.0, 0.15, "left top", keep_upright=False)
        self.assertLess(r_gr[0], 10.0)
        self.assertAlmostEqual(r_gr[2], 10.0, places=6)
        self.assertLess(r_gr[1], 10.0)
        self.assertAlmostEqual(r_gr[3], 10.0, places=6)

        extra = (
            '\t\t(fp_circle (center 0 -1.6) (end 0.3 -1.6) (stroke (width 0.15) (type solid)) (fill solid) (layer "F.SilkS") (uuid "dot-1"))\n'
            '\t\t(property "Value" "do not hide me" (at 0 1.6 0 unlocked) (hide no) (layer "F.SilkS") (uuid "val-1") (effects (font (size 1 1) (thickness 0.15))))\n'
        )
        inner = _fp_block("U1", 12.0, 12.0, crtyd=0.8, extra=extra)
        path = _write_temp_pcb(_wrap_pcb(30, 30, inner))
        try:
            pcb = parse_kicad_pcb(path)
            out = beautify_labels(pcb, path, LabelConfig(board_edge_clearance=0.2))
        finally:
            os.unlink(path)
        (res,) = out["results"]
        self.assertTrue(res.changed)
        self.assertTrue(out["summary"]["silk_graphics_checked"])
        self.assertEqual(out["summary"]["audit_silk_graphic_overlaps"], 0)
        self.assertGreater(math.hypot(res.world_x - 12.0, res.world_y - 10.4), 0.7)
        self.assertGreater(math.hypot(res.world_x - 12.0, res.world_y - 13.6), 0.7)

    def test_passive_bank_alignment_and_bounds(self):
        inner = "".join(
            _fp_block(f"R{i+1}", 10.0 + i * 3.5, 12.0, crtyd=0.7)
            for i in range(6)
        )
        path = _write_temp_pcb(_wrap_pcb(45, 25, inner))
        try:
            pcb = parse_kicad_pcb(path)
            out = beautify_labels(pcb, path, LabelConfig(board_edge_clearance=0.3))
        finally:
            os.unlink(path)
        self.assertEqual(out["summary"]["passive_banks_aligned"], 1)
        ys = [round(r.world_y, 3) for r in out["results"] if r.changed]
        self.assertEqual(len(ys), 6)
        self.assertEqual(len(set(ys)), 1, f"expected aligned row baseline, got {ys}")

        # Codex HIGH #2: mismatched courtyard heights must NOT push a part 3mm past max_distance=0
        inner_tall = (
            _fp_block("R1", 10.0, 12.0, crtyd=0.25)
            + _fp_block("R2", 13.0, 12.0, crtyd=3.25)
            + _fp_block("R3", 16.0, 12.0, crtyd=0.25)
        )
        path2 = _write_temp_pcb(_wrap_pcb(30, 30, inner_tall))
        try:
            pcb2 = parse_kicad_pcb(path2)
            out2 = beautify_labels(pcb2, path2, LabelConfig(
                size=0.4, min_size=0.4, max_distance=0.0, board_edge_clearance=0.1))
            r1 = {r.reference: r for r in out2["results"]}["R1"]
            self.assertLess(abs(r1.world_y - 12.0), 1.5)
        finally:
            os.unlink(path2)

    def test_config_validation_and_project_floor(self):
        pcb = PCBData(
            board_info=BoardInfo(layers={0: "F.Cu"}, copper_layers=["F.Cu"],
                                 board_bounds=(0.0, 0.0, 20.0, 20.0)),
            nets={}, footprints={}, vias=[], segments=[], pads_by_net={},
        )
        for bad_kw in [
            dict(size=0.0),
            dict(size=-1.0),
            dict(min_size=0.0),
            dict(size_step=0.0),
            dict(size_step=1e-20),  # Codex MEDIUM #13 non-terminating loop guard
            dict(size_step=-0.05),
            dict(thickness=0.0),
            dict(size=0.6, min_size=0.8),
            dict(silk_pad_clearance=-0.1),
            dict(label_clearance=-0.05),
            dict(max_distance=-1.0),
            dict(board_edge_clearance=-0.1),
            dict(orientation="diagonal"),
            dict(size=float("nan")),
        ]:
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad_kw}"):
                beautify_labels(pcb, None, LabelConfig(**bad_kw))

        path = _write_temp_pcb(_wrap_pcb(4.4, 4.4, _fp_block("U1", 2.2, 2.2, crtyd=1.0)))
        pro_path = os.path.splitext(path)[0] + ".kicad_pro"
        try:
            with open(pro_path, "w", encoding="utf-8") as f:
                json.dump({"board": {"design_settings": {"rules": {
                    "min_text_height": 0.85, "min_text_thickness": 0.12
                }}}}, f)
            out = beautify_labels(parse_kicad_pcb(path), path,
                                  LabelConfig(board_edge_clearance=0.1))
            self.assertAlmostEqual(out["summary"]["effective_min_size"], 0.85)
            self.assertAlmostEqual(out["summary"]["effective_thickness_floor"], 0.12)
            self.assertEqual(out["results"][0].action, "unchanged")
        finally:
            os.unlink(path)
            if os.path.exists(pro_path):
                os.unlink(pro_path)

    def test_zero_margin_cutout_collinear_vertices_and_writer_whitespace(self):
        # Codex HIGH #5: cutout with collinear vertices on the rect boundary at margin=0
        # must still be blocked by beautify_labels!
        cutout_poly = (
            '\t(gr_poly (pts (xy 4 2) (xy 6 2) (xy 6 4) (xy 6 6) (xy 6 8) '
            '(xy 4 8) (xy 4 6) (xy 4 4)) (layer "Edge.Cuts") (uuid "cut-1"))\n'
        )
        # Put R1 at (5.0, 9.2) so 'above' would bridge across x=[4,6], y=[2,8] cutout
        inner = cutout_poly + _fp_block("R1", 5.0, 9.2, crtyd=0.6)
        path = _write_temp_pcb(_wrap_pcb(20, 20, inner))
        try:
            pcb = parse_kicad_pcb(path)
            out = beautify_labels(pcb, path, LabelConfig(board_edge_clearance=0.0))
            (r1,) = out["results"]
            self.assertTrue(r1.changed)
            # Label center must NOT sit inside the cutout x in [4,6], y in [2,8]
            self.assertFalse(4.0 <= r1.world_x <= 6.0 and 2.0 <= r1.world_y <= 8.0)
        finally:
            os.unlink(path)

        # Codex MEDIUM #12: writer handles BOTH leading and trailing whitespace `( at 0 0 0 )`
        node_ws = (
            '\t(footprint "test:FP"\n'
            '\t\t(layer "F.Cu") (uuid "fp-R1") (at 5 5)\n'
            '\t\t(property "Reference" "R1" ( at 0 0 0 ) (layer "F.SilkS") (uuid "ref-R1")\n'
            '\t\t\t(effects (font (size 1 1) (thickness 0.15))))\n'
            '\t\t(pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu") (uuid "p1"))\n'
            '\t)\n'
        )
        path2 = _write_temp_pcb(_wrap_pcb(15, 15, node_ws))
        out_path = _write_temp_pcb("")
        try:
            res = LabelResult("R1", "placed", at_x=0.0, at_y=-1.5,
                              file_rotation=0.0, size=1.0, thickness=0.15)
            write_label_output(path2, out_path, [res])
            reparsed = parse_kicad_pcb(out_path)
            self.assertAlmostEqual(reparsed.footprints["R1"].ref_label.at_y, -1.5)
        finally:
            os.unlink(path2)
            os.unlink(out_path)

    def test_literal_vs_duplicate_tilde_ref_and_ulx3s_gate(self):
        # Codex MEDIUM #8: literal TP4~2 (when TP4 is absent) keeps full 5-char width;
        # duplicate TP4~2 (when TP4 is present) uses 3-char width of "TP4".
        lbl = RefLabel(at_x=0.0, at_y=0.0, rotation=0.0, size_h=1.0, size_w=1.0, thickness=0.15)
        fp_dup = Footprint(reference="TP4~2", footprint_name="TP", x=10.0, y=10.0,
                           rotation=0.0, layer="F.Cu", ref_label=lbl)
        r_lit = label_world_rect(fp_dup, lbl, known_refs={"TP4~2"})
        self.assertAlmostEqual(r_lit[2] - r_lit[0], label_box("TP4~2", 1.0, 0.15)[0], places=6)
        r_dup = label_world_rect(fp_dup, lbl, known_refs={"TP4", "TP4~2"})
        self.assertAlmostEqual(r_dup[2] - r_dup[0], label_box("TP4", 1.0, 0.15)[0], places=6)

        # Real-board ULX3S gate: zero newly introduced label overlaps!
        ulx = os.path.join(KICAD_FILES, "ulx3s.kicad_pcb")
        pcb = parse_kicad_pcb(ulx)
        out = beautify_labels(pcb, ulx, LabelConfig())
        s = out["summary"]
        self.assertEqual(s["audit_new_label_overlaps"], 0, s)
        self.assertEqual(s["audit_pad_overlaps"], 0, s)
        self.assertEqual(s["audit_exposed_via_overlaps"], 0, s)
        self.assertLessEqual(s["unchanged"], 2, s)
        self.assertGreaterEqual(s["passive_banks_aligned"], 1, s)


if __name__ == "__main__":
    unittest.main()
