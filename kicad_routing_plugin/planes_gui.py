"""
KiCad Routing Tools - Planes GUI Components

Provides wx-based panels for power/ground plane (pour) creation.
Plane REPAIR is a default part of every route.py run since #562 -- the
route step's in-run plane finalize owns taps, region joins, and the
kicad-oracle completion verify; there is no repair mode here anymore.
"""

import os
import sys
import wx

# Add parent directory to path
PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(PLUGIN_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# #522 layout: the engine modules live in py_router/ under the repo root.
# The exists() guard keeps a FLAT installed layout (PCM zip) working too.
_ENGINE_DIR = os.path.join(ROOT_DIR, 'py_router')
if os.path.isdir(_ENGINE_DIR) and _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)
# py_placer/ holds the placement package (placement.groups / .fanout_clearance
# are imported from here) and py_tools/ the instruments. Same exists() guard so
# a FLAT installed layout (PCM zip) keeps working.
for _sib in ('py_placer', 'py_tools'):
    _d = os.path.join(ROOT_DIR, _sib)
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.append(_d)

import routing_defaults as defaults
from kicad_parser import mm_to_iu
from .fanout_gui import NetSelectionPanel
from .gui_utils import StdoutRedirector, board_minima_from_live


def _live_board_edge_clearance():
    """The LIVE board's declared copper-to-edge rule in mm, else 0.0.

    The GUI counterpart of the CLI's
    ``board_constraint(input_file, 'min_copper_edge_clearance')``: both
    fronts must inset a pour by whatever the board declares, or they build
    different pour outlines and every downstream consumer of the exact fill
    (notably the plane-fragility cost field) diverges with them.

    0.0 means "the board declares nothing", which the caller reads as
    fall-back-to-PLANE_EDGE_CLEARANCE -- the same meaning board_constraint's
    None carries on the CLI side.
    """
    try:
        import pcbnew
        board = pcbnew.GetBoard()
        if board is None:
            return 0.0
        return (board.GetDesignSettings().m_CopperEdgeClearance or 0) / 1e6
    except Exception:
        return 0.0


def parse_plane_mappings_result(value, copper_layers, net_names):
    """Parse a /recommend-plane-mappings RESULT line (issue #53).

    Format: assignment groups separated by ';', nets within a group joined
    by '|', one copper layer per group after the final ':', e.g.
    'GND:In1.Cu;VCC|+3V3:In2.Cu'.

    Returns (assignments, notes): assignments as the panel's
    (nets_list, layers_list) tuples (empty if nothing valid), notes listing
    what was rejected. Unknown nets and non-copper layers are dropped.
    """
    assignments, notes = [], []
    copper = set(copper_layers)
    known = set(net_names)
    for group in str(value).split(";"):
        group = group.strip()
        if not group:
            continue
        nets_part, sep, layer = group.rpartition(":")
        layer = layer.strip()
        if not sep or not nets_part:
            notes.append(f"plane mappings: unparseable group {group!r}")
            continue
        if layer not in copper:
            notes.append(f"plane mappings: {layer!r} is not a copper layer, group dropped")
            continue
        nets = [n.strip() for n in nets_part.split("|") if n.strip()]
        unknown = [n for n in nets if n not in known]
        nets = [n for n in nets if n in known]
        if unknown:
            notes.append(f"plane mappings: unknown nets {unknown} dropped")
        if nets:
            assignments.append((nets, [layer]))
        else:
            notes.append(f"plane mappings: group {group!r} had no known nets")
    return assignments, notes


class PlaneAssignmentPanel(wx.Panel):
    """Panel for managing net-to-layer assignments for plane creation.

    Each assignment maps a group of nets (joined with "|") to one or more target layers.
    """

    def __init__(self, parent, pcb_data, get_selected_nets_callback, on_ask_ai=None):
        """
        Create a plane assignment panel.

        Args:
            parent: Parent window
            pcb_data: PCBData object with board info
            get_selected_nets_callback: Function that returns currently selected nets
            on_ask_ai: Callback for the "Ask AI" button that recommends
                net -> layer mappings (issue #53); button hidden if None.
        """
        super().__init__(parent)
        self.pcb_data = pcb_data
        self.get_selected_nets = get_selected_nets_callback
        self.on_ask_ai = on_ask_ai
        self.assignments = []  # List of (nets_list, layers_list) tuples

        self._create_ui()

    def _create_ui(self):
        """Create the panel UI."""
        sizer = wx.BoxSizer(wx.VERTICAL)

        # Assignment list - capped at ~3 visible rows; scrolls internally when overflowing.
        self.assignment_list = wx.ListBox(self, style=wx.LB_EXTENDED)
        self.assignment_list.SetToolTip("Net → Layer assignments. Select and click Remove to delete.")
        row_h = self.assignment_list.GetCharHeight() + 2
        list_h = row_h * 3 + 8  # 3 rows + a little frame padding
        self.assignment_list.SetMinSize((-1, list_h))
        self.assignment_list.SetMaxSize((-1, list_h))
        sizer.Add(self.assignment_list, 0, wx.EXPAND | wx.BOTTOM, 5)

        # Layer selection with checkboxes
        layer_label = wx.StaticText(self, label="Target Layers:")
        sizer.Add(layer_label, 0, wx.BOTTOM, 2)

        # Checkbox grid for layers, 5 per row. A GridSizer (not WrapSizer) on
        # purpose: WrapSizer's reported min height depends on the width of the
        # last layout pass, and a pass at a narrow width can make it claim one
        # row PER LAYER - on a 10-layer board that inflated the assignments
        # box and crushed the options area below (user-reported mis-spacing).
        copper_layers = self._get_copper_layers()
        layer_sizer = wx.GridSizer(cols=5, hgap=10, vgap=4)
        self.layer_checks = {}
        for layer in copper_layers:
            cb = wx.CheckBox(self, label=layer)
            cb.SetToolTip(f"Include {layer} in this assignment")
            self.layer_checks[layer] = cb
            layer_sizer.Add(cb, 0)

        sizer.Add(layer_sizer, 0, wx.EXPAND | wx.BOTTOM, 5)

        # Buttons row
        btn_sizer = wx.BoxSizer(wx.HORIZONTAL)

        self.add_btn = wx.Button(self, label="Add Assignment")
        self.add_btn.SetToolTip("Add selected nets to checked layers")
        self.add_btn.Bind(wx.EVT_BUTTON, self._on_add)
        btn_sizer.Add(self.add_btn, 1, wx.RIGHT, 5)

        self.remove_btn = wx.Button(self, label="Remove")
        self.remove_btn.SetToolTip("Remove selected assignments")
        self.remove_btn.Bind(wx.EVT_BUTTON, self._on_remove)
        btn_sizer.Add(self.remove_btn, 0)

        if self.on_ask_ai is not None:
            self.ask_claude_btn = wx.Button(self, label="Ask AI", style=wx.BU_EXACTFIT)
            self.ask_claude_btn.SetToolTip(
                "Run the recommend-plane-mappings skill: recommends which nets "
                "deserve planes and on which layers (GND adjacency, GND/VCC pairing), "
                "then fills this assignment list. Takes a few minutes.")
            self.ask_claude_btn.Bind(wx.EVT_BUTTON, lambda event: self.on_ask_ai())
            btn_sizer.Add(self.ask_claude_btn, 0, wx.LEFT, 5)

        sizer.Add(btn_sizer, 0, wx.EXPAND)

        self.SetSizer(sizer)

    def _get_copper_layers(self):
        """Get list of copper layer names from PCB data."""
        # Try to get from board_info if available
        if hasattr(self.pcb_data, 'board_info') and self.pcb_data.board_info:
            if hasattr(self.pcb_data.board_info, 'copper_layers'):
                return self.pcb_data.board_info.copper_layers

        # Fallback to common layer names
        return ['F.Cu', 'In1.Cu', 'In2.Cu', 'In3.Cu', 'In4.Cu', 'B.Cu']

    def _get_selected_layers(self):
        """Get list of currently checked layer names."""
        return [layer for layer, cb in self.layer_checks.items() if cb.GetValue()]

    def _on_add(self, event):
        """Add selected nets as a new assignment."""
        selected_nets = list(self.get_selected_nets())
        if not selected_nets:
            wx.MessageBox(
                "Please select nets from the left panel first.",
                "No Nets Selected",
                wx.OK | wx.ICON_WARNING
            )
            return

        selected_layers = self._get_selected_layers()
        if not selected_layers:
            wx.MessageBox(
                "Please check at least one target layer.",
                "No Layers Selected",
                wx.OK | wx.ICON_WARNING
            )
            return

        # Add assignment
        self.assignments.append((selected_nets, selected_layers))
        self._refresh_list()

        # Clear layer checkboxes for next assignment
        for cb in self.layer_checks.values():
            cb.SetValue(False)

    def _on_remove(self, event):
        """Remove selected assignments."""
        selections = list(self.assignment_list.GetSelections())
        if not selections:
            return

        # Remove in reverse order to maintain indices
        for idx in sorted(selections, reverse=True):
            if idx < len(self.assignments):
                del self.assignments[idx]

        self._refresh_list()

    def _refresh_list(self):
        """Refresh the assignment list display."""
        self.assignment_list.Clear()
        for nets, layers in self.assignments:
            # Truncate display if too long
            nets_str = ", ".join(nets)
            if len(nets_str) > 25:
                nets_str = nets_str[:22] + "..."
            layers_str = ", ".join(layers)
            if len(layers_str) > 20:
                layers_str = layers_str[:17] + "..."
            self.assignment_list.Append(f"{nets_str} → {layers_str}")

    def get_assignments(self):
        """Get all assignments as list of (nets_list, layer) tuples."""
        return list(self.assignments)

    def set_assignments(self, assignments):
        """Set assignments from a list of (nets_list, layer) tuples."""
        self.assignments = list(assignments)
        self._refresh_list()

    def clear_assignments(self):
        """Clear all assignments."""
        self.assignments = []
        self._refresh_list()


class CreatePlanesOptionsPanel(wx.Panel):
    """Options panel for creating copper planes (route_planes.py)."""

    def __init__(self, parent, on_ask_ai=None):
        """Create the options panel.

        Args:
            on_ask_ai: Callback for the "Ask AI" button next to the
                GND via distance field (issue #39); button hidden if None.
        """
        super().__init__(parent)
        self.on_ask_ai = on_ask_ai
        self._create_ui()

    def _create_ui(self):
        """Create the panel UI."""
        sizer = wx.BoxSizer(wx.VERTICAL)

        # Zone parameters
        zone_box = wx.StaticBox(self, label="Zone Parameters")
        zone_sizer = wx.StaticBoxSizer(zone_box, wx.VERTICAL)

        grid = wx.FlexGridSizer(cols=2, hgap=10, vgap=5)
        grid.AddGrowableCol(1)

        # Zone clearance
        grid.Add(wx.StaticText(self, label="Zone Clearance (mm):"), 0, wx.ALIGN_CENTER_VERTICAL)
        # Checkbox + spin row, SAME convention as the basic tab's geometry
        # floors (track width etc.): UNCHECKED = automatic (pour follows the
        # routed Min Clearance, auto-stepping toward the fab floor when a
        # dense BGA lattice can't be threaded -- the ottercast sealed-field
        # fix); CHECKING the box overrides with the typed value.
        r = defaults.PARAM_RANGES['plane_zone_clearance']
        _zrow = wx.BoxSizer(wx.HORIZONTAL)
        self.zone_clearance_check = wx.CheckBox(self, label="")
        self.zone_clearance_check.SetValue(False)
        self.zone_clearance_check.SetToolTip(
            "Override the zone (pour) clearance (unchecked = follow Min "
            "Clearance, auto-reduced to thread dense BGA fields).")
        self.zone_clearance = wx.SpinCtrlDouble(self, min=r['min'], max=r['max'],
                                                 initial=defaults.PLANE_ZONE_CLEARANCE, inc=r['inc'])
        self.zone_clearance.SetDigits(r['digits'])
        self.zone_clearance.SetToolTip("Clearance from zone fill to other copper")
        self.zone_clearance.Enable(False)
        self.zone_clearance_check.Bind(
            wx.EVT_CHECKBOX,
            lambda evt: self.zone_clearance.Enable(evt.IsChecked()))
        _zrow.Add(self.zone_clearance_check, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        _zrow.Add(self.zone_clearance, 1, wx.EXPAND)
        grid.Add(_zrow, 0, wx.EXPAND)

        zone_sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 5)
        # #581: the via-in-pad policy controls (Allow via-in-pad checkbox +
        # Same-net Pad Clearance spin) moved to the TOP of the Basic tab's
        # Options box -- one policy shared by every step; this tab reads it
        # through get_shared_params.

        # #487: thermal-relief pad connections (the zone writer always
        # supported them; every front hardcoded solid). Control named after
        # the engine param so AI plans can set it.
        self.thermal_relief = wx.CheckBox(self, label="Thermal relief pad connections")
        self.thermal_relief.SetValue(False)
        self.thermal_relief.SetToolTip(
            "Connect pads to the pour with thermal-relief spokes instead of solid "
            "copper (easier hand soldering/rework; solid = lowest impedance)")
        zone_sizer.Add(self.thermal_relief, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)

        self.thermal_vias = wx.CheckBox(self, label="Thermal via arrays under exposed pads")
        self.thermal_vias.SetValue(defaults.THERMAL_VIAS)
        self.thermal_vias.SetToolTip(
            "Give exposed/thermal pads (>= 2mm both axes) a lattice of vias into "
            "the plane instead of a single shared via (#487)")
        zone_sizer.Add(self.thermal_vias, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)

        # route_planes.py --skip-existing-zones, named after the create_plane
        # param. Unchecked is the CLI default: a net's pour already on the
        # target layer is REPLACED by one at this run's settings.
        self.skip_existing_zones = wx.CheckBox(
            self, label="Skip existing zones (keep a net's pour already on the layer)")
        self.skip_existing_zones.SetValue(False)
        self.skip_existing_zones.SetToolTip(
            "Checked: a net that already has a pour on the target layer keeps "
            "it as it is (no new zone; thermal via arrays and stitching still "
            "apply). Unchecked (the CLI default): that pour is replaced by one "
            "at this run's clearance, minimum width and outline. A pour that "
            "also covers other layers is never deleted either way, and other "
            "nets' pours on the layer are always kept.")
        zone_sizer.Add(self.skip_existing_zones, 0,
                       wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)

        sizer.Add(zone_sizer, 0, wx.EXPAND | wx.BOTTOM, 5)

        # (No Blocker Handling box: the pour step does no routing (#562
        # pours-first -- unconditional, the tap machinery is deleted, there
        # is no kill switch), so there are no tap corridors to rip.
        # route_planes.py has no --rip-blocker-nets anymore either; only the
        # standalone repair_planes.py utility keeps it, for boards routed
        # outside the chain.)

        # Area via stitching (#485). Controls named after the engine params
        # (stitch_vias / stitch_pitch) so AI plans can set them.
        stitch_box = wx.StaticBox(self, label="Area Via Stitching")
        stitch_sizer = wx.StaticBoxSizer(stitch_box, wx.VERTICAL)

        self.stitch_vias = wx.CheckBox(self, label="Stitch plane layers with a via lattice")
        self.stitch_vias.SetValue(False)
        self.stitch_vias.SetToolTip(
            "Bond each plane net's pours across layers with a periodic via "
            "lattice (EMI/SI practice). Applies to the selected plane nets "
            "that own 2+ plane layers; every site is checked against the "
            "predicted zone fill and the same clearance/hole-to-hole/edge "
            "checks as any routed via.")
        stitch_sizer.Add(self.stitch_vias, 0, wx.ALL, 5)

        self.stitch_edge_fence = wx.CheckBox(
            self, label="Board-edge via fence (EMI guard ring)")
        self.stitch_edge_fence.SetValue(False)
        self.stitch_edge_fence.SetToolTip(
            "Add a row of stitching vias tracking the board outline(s). Same "
            "net rule and site checks as the lattice; works with or without "
            "it.")
        stitch_sizer.Add(self.stitch_edge_fence, 0,
                         wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)

        stitch_grid = wx.FlexGridSizer(cols=2, hgap=10, vgap=5)
        stitch_grid.AddGrowableCol(1)
        stitch_grid.Add(wx.StaticText(self, label="Lattice Pitch (mm):"), 0,
                        wx.ALIGN_CENTER_VERTICAL)
        r = defaults.PARAM_RANGES['stitch_pitch']
        self.stitch_pitch = wx.SpinCtrlDouble(self, min=r['min'], max=r['max'],
                                              initial=defaults.STITCH_PITCH,
                                              inc=r['inc'])
        self.stitch_pitch.SetDigits(r['digits'])
        self.stitch_pitch.SetToolTip("Spacing between stitching vias")
        stitch_grid.Add(self.stitch_pitch, 0, wx.EXPAND)

        stitch_grid.Add(wx.StaticText(self, label="Max Frequency (MHz, 0=off):"),
                        0, wx.ALIGN_CENTER_VERTICAL)
        r = defaults.PARAM_RANGES['stitch_max_freq']
        self.stitch_max_freq = wx.SpinCtrlDouble(self, min=r['min'], max=r['max'],
                                                 initial=0.0, inc=r['inc'])
        self.stitch_max_freq.SetDigits(r['digits'])
        self.stitch_max_freq.SetToolTip(
            "Maximum frequency of interest: derives the pitch as lambda/20 "
            "from the stackup's dielectric (overrides Lattice Pitch). 0 = "
            "use Lattice Pitch as-is.")
        stitch_grid.Add(self.stitch_max_freq, 0, wx.EXPAND)

        stitch_grid.Add(wx.StaticText(self, label="Fence Pitch (mm, 0=lattice):"),
                        0, wx.ALIGN_CENTER_VERTICAL)
        r = defaults.PARAM_RANGES['stitch_fence_pitch']
        self.stitch_fence_pitch = wx.SpinCtrlDouble(self, min=r['min'],
                                                    max=r['max'],
                                                    initial=0.0, inc=r['inc'])
        self.stitch_fence_pitch.SetDigits(r['digits'])
        self.stitch_fence_pitch.SetToolTip(
            "Via spacing along the edge fence. 0 = follow the lattice pitch.")
        stitch_grid.Add(self.stitch_fence_pitch, 0, wx.EXPAND)

        stitch_grid.Add(wx.StaticText(self, label="Fence Inset (mm, 0=auto):"),
                        0, wx.ALIGN_CENTER_VERTICAL)
        r = defaults.PARAM_RANGES['stitch_inset']
        self.stitch_inset = wx.SpinCtrlDouble(self, min=r['min'], max=r['max'],
                                              initial=0.0, inc=r['inc'])
        self.stitch_inset.SetDigits(r['digits'])
        self.stitch_inset.SetToolTip(
            "Distance from the board edge to the fence via centers. 0 = "
            "auto (edge clearance + the pour's fill margin).")
        stitch_grid.Add(self.stitch_inset, 0, wx.EXPAND)
        stitch_sizer.Add(stitch_grid, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)
        sizer.Add(stitch_sizer, 0, wx.EXPAND | wx.BOTTOM, 5)

        # GND Return Vias section
        gnd_box = wx.StaticBox(self, label="GND Return Vias")
        gnd_sizer = wx.StaticBoxSizer(gnd_box, wx.VERTICAL)

        self.add_gnd_vias_check = wx.CheckBox(self, label="Add GND vias near signal vias")
        self.add_gnd_vias_check.SetToolTip("Add GND vias near signal vias for return current path")
        gnd_sizer.Add(self.add_gnd_vias_check, 0, wx.ALL, 5)

        # GND via parameters
        gnd_grid = wx.FlexGridSizer(cols=2, hgap=10, vgap=5)
        gnd_grid.AddGrowableCol(1)

        gnd_grid.Add(wx.StaticText(self, label="Max Distance (mm):"), 0, wx.ALIGN_CENTER_VERTICAL)
        r = defaults.PARAM_RANGES['gnd_via_distance']
        self.gnd_via_distance = wx.SpinCtrlDouble(self, min=r['min'], max=r['max'],
                                                   initial=defaults.GND_VIA_DISTANCE, inc=r['inc'])
        self.gnd_via_distance.SetDigits(r['digits'])
        self.gnd_via_distance.SetToolTip("Maximum distance from signal via to place GND via")
        if self.on_ask_ai is not None:
            dist_sizer = wx.BoxSizer(wx.HORIZONTAL)
            dist_sizer.Add(self.gnd_via_distance, 1, wx.EXPAND | wx.RIGHT, 5)
            self.ask_claude_btn = wx.Button(self, label="Ask AI", style=wx.BU_EXACTFIT)
            self.ask_claude_btn.SetToolTip(
                "Run the find-high-speed-nets skill: looks up component datasheets to "
                "classify nets by speed and recommends this distance for GND return "
                "vias. Takes a few minutes (web lookups).")
            self.ask_claude_btn.Bind(wx.EVT_BUTTON, lambda event: self.on_ask_ai())
            dist_sizer.Add(self.ask_claude_btn, 0)
            gnd_grid.Add(dist_sizer, 0, wx.EXPAND)
        else:
            gnd_grid.Add(self.gnd_via_distance, 0, wx.EXPAND)

        gnd_grid.Add(wx.StaticText(self, label="GND Net Name:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.gnd_via_net = wx.TextCtrl(self, value=defaults.GND_VIA_NET)
        self.gnd_via_net.SetToolTip(
            "Pin GND return vias to this net. Leave EMPTY for auto: each signal "
            "returns to its own ground domain (plain GND on a board with one "
            "ground; AGND/DGND matched per signal on a split-ground board). "
            "Matches the CLI --gnd-via-net default.")
        gnd_grid.Add(self.gnd_via_net, 0, wx.EXPAND)

        gnd_sizer.Add(gnd_grid, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)
        sizer.Add(gnd_sizer, 0, wx.EXPAND | wx.BOTTOM, 5)

        # route_planes.py's zone-width and shared-layer knobs. Controls named
        # after the create_plane params (min_thickness, plane_max_iterations,
        # voronoi_seed_interval) so a plan step replaying --min-thickness /
        # --plane-max-iterations / --voronoi-seed-interval sets them, and each
        # starts at the CLI's argparse default.
        adv_box = wx.StaticBox(self, label="Zone Width & Shared Layers (advanced)")
        adv_sizer = wx.StaticBoxSizer(adv_box, wx.VERTICAL)
        adv_grid = wx.FlexGridSizer(cols=2, hgap=10, vgap=5)
        adv_grid.AddGrowableCol(1)

        adv_grid.Add(wx.StaticText(self, label="Min Zone Width (mm):"), 0,
                     wx.ALIGN_CENTER_VERTICAL)
        r = defaults.PARAM_RANGES['plane_min_thickness']
        self.min_thickness = wx.SpinCtrlDouble(
            self, min=r['min'], max=r['max'],
            initial=defaults.PLANE_MIN_THICKNESS, inc=r['inc'])
        self.min_thickness.SetDigits(r['digits'])
        self.min_thickness.SetToolTip(
            "Minimum width of the poured copper: KiCad drops fill thinner "
            "than this (route_planes.py --min-thickness)")
        adv_grid.Add(self.min_thickness, 0, wx.EXPAND)

        adv_grid.Add(wx.StaticText(self, label="Shared-Layer Max Iterations:"),
                     0, wx.ALIGN_CENTER_VERTICAL)
        r = defaults.PARAM_RANGES['max_iterations']
        self.plane_max_iterations = wx.SpinCtrl(
            self, min=r['min'], max=r['max'],
            initial=defaults.MAX_ITERATIONS)
        self.plane_max_iterations.SetToolTip(
            "A* iteration budget for routing the spines that split a plane "
            "layer several nets share (route_planes.py --plane-max-iterations)")
        adv_grid.Add(self.plane_max_iterations, 0, wx.EXPAND)

        adv_grid.Add(wx.StaticText(self, label="Shared-Layer Seed Interval (mm):"),
                     0, wx.ALIGN_CENTER_VERTICAL)
        r = defaults.PARAM_RANGES['voronoi_seed_interval']
        self.voronoi_seed_interval = wx.SpinCtrlDouble(
            self, min=r['min'], max=r['max'],
            initial=defaults.VORONOI_SEED_INTERVAL, inc=r['inc'])
        self.voronoi_seed_interval.SetDigits(r['digits'])
        self.voronoi_seed_interval.SetToolTip(
            "Longest gap between a spine's Voronoi seeds when several nets "
            "share a plane layer: smaller follows each spine more closely "
            "(route_planes.py --voronoi-seed-interval)")
        adv_grid.Add(self.voronoi_seed_interval, 0, wx.EXPAND)

        adv_sizer.Add(adv_grid, 0, wx.EXPAND | wx.ALL, 5)
        sizer.Add(adv_sizer, 0, wx.EXPAND)

        self.SetSizer(sizer)

    def get_config(self):
        """Get the configuration values."""
        return {
            'zone_clearance': (self.zone_clearance.GetValue()
                               if self.zone_clearance_check.GetValue() else None),
            'add_gnd_vias': self.add_gnd_vias_check.GetValue(),
            'gnd_via_distance': self.gnd_via_distance.GetValue(),
            'gnd_via_net': self.gnd_via_net.GetValue(),
            'thermal_relief': self.thermal_relief.GetValue(),
            'thermal_vias': self.thermal_vias.GetValue(),
            'skip_existing_zones': self.skip_existing_zones.GetValue(),
            'stitch_vias': self.stitch_vias.GetValue(),
            'stitch_pitch': self.stitch_pitch.GetValue(),
            # 0 = auto/off in the controls -> None for the engine (CLI parity)
            'stitch_edge_fence': self.stitch_edge_fence.GetValue(),
            'stitch_fence_pitch': self.stitch_fence_pitch.GetValue() or None,
            'stitch_inset': self.stitch_inset.GetValue() or None,
            'stitch_max_freq': self.stitch_max_freq.GetValue() or None,
            'min_thickness': self.min_thickness.GetValue(),
            'plane_max_iterations': int(self.plane_max_iterations.GetValue()),
            'voronoi_seed_interval': self.voronoi_seed_interval.GetValue(),
        }


# (RepairPlanesOptionsPanel is GONE, #562: plane repair is a default part
# of every route.py run -- the in-run plane finalize runs the repair engine
# (pad taps + region joins), the plane-copper cleanup, and the kicad-oracle
# exact-fill verify at the ROUTE step's parameters. The standalone
# repair_planes.py CLI remains for boards routed outside the
# chain; it needs no GUI surface.)


class PlanesTab(wx.Panel):
    """Tab for copper plane (pour) creation -- repair lives in the route step (#562)."""

    def __init__(self, parent, pcb_data, board_filename,
                 get_shared_params=None, on_planes_complete=None,
                 get_connectivity_check=None, append_log=None,
                 sync_pcb_data_callback=None, get_ai_params=None):
        """
        Create the planes tab.

        Args:
            parent: Parent notebook
            pcb_data: PCBData object
            board_filename: Path to the PCB file
            get_shared_params: Callback to get shared parameters from Basic tab
            on_planes_complete: Callback when planes operation finishes
            get_connectivity_check: Callback that returns connectivity check function
            append_log: Callback to append text to log
            sync_pcb_data_callback: Callback to sync pcb_data from board
            get_ai_params: Callback returning the AI tab's
                {'model', 'effort'} selections for headless runs
        """
        super().__init__(parent)
        self.pcb_data = pcb_data
        self.board_filename = board_filename
        self.get_shared_params = get_shared_params
        self.get_ai_params = get_ai_params
        self.on_planes_complete = on_planes_complete
        self.get_connectivity_check = get_connectivity_check
        self.append_log = append_log
        self.sync_pcb_data_callback = sync_pcb_data_callback
        self._routing_thread = None
        self._cancel_requested = False

        self._create_ui()

        # Set up connectivity check
        if self.get_connectivity_check:
            self.net_panel.set_check_function(self.get_connectivity_check())

    def _create_ui(self):
        """Create the tab UI."""
        main_sizer = wx.BoxSizer(wx.HORIZONTAL)

        # Left side: Net selection
        net_box = wx.StaticBox(self, label="Net Selection")
        net_box_sizer = wx.StaticBoxSizer(net_box, wx.VERTICAL)

        self.net_panel = NetSelectionPanel(
            self, self.pcb_data,
            instructions="Select nets for plane creation (e.g., GND, VCC)...",
            show_hide_checkbox=True,
            show_component_dropdown=True,
            show_hide_differential=False,
        )
        net_box_sizer.Add(self.net_panel, 1, wx.EXPAND)

        main_sizer.Add(net_box_sizer, 1, wx.EXPAND | wx.ALL, 5)

        # Right side: Mode, layers, options, buttons
        right_sizer = wx.BoxSizer(wx.VERTICAL)

        # (No Mode selector, #562: repair is part of routing now; this tab
        # creates pours + via features only.)

        # Plane assignments
        self.assign_box = wx.StaticBox(self, label="Net → Layer Assignments")
        self.assign_sizer = wx.StaticBoxSizer(self.assign_box, wx.VERTICAL)

        self.assignment_panel = PlaneAssignmentPanel(
            self, self.pcb_data,
            get_selected_nets_callback=lambda: self.net_panel.get_selected_nets(),
            on_ask_ai=self._on_ask_ai_plane_mappings
        )
        self.assign_sizer.Add(self.assignment_panel, 1, wx.EXPAND | wx.ALL, 5)

        right_sizer.Add(self.assign_sizer, 0, wx.EXPAND | wx.BOTTOM, 5)

        # Scrollable container for the mode-specific options panels.
        # Spans the available height between Net→Layer Assignments and Status
        # so when the active options panel doesn't fit, a vertical scrollbar
        # appears here instead of squashing or pushing other sections offscreen.
        self.options_scroll = wx.ScrolledWindow(self, style=wx.VSCROLL | wx.TAB_TRAVERSAL)
        options_scroll_sizer = wx.BoxSizer(wx.VERTICAL)

        # Create options panel
        self.create_options = CreatePlanesOptionsPanel(
            self.options_scroll, on_ask_ai=self._on_ask_ai_gnd_via)
        options_scroll_sizer.Add(self.create_options, 0, wx.EXPAND | wx.BOTTOM, 5)

        self.options_scroll.SetSizer(options_scroll_sizer)
        self.options_scroll.SetScrollRate(0, 10)
        self.options_scroll.FitInside()
        # Floor: never let the surrounding boxes crush the options area below
        # ~6 parameter rows (it scrolls internally beyond that).
        self.options_scroll.SetMinSize((-1, 240))
        right_sizer.Add(self.options_scroll, 1, wx.EXPAND | wx.BOTTOM, 5)

        # Status
        status_box = wx.StaticBox(self, label="Status")
        status_sizer = wx.StaticBoxSizer(status_box, wx.VERTICAL)

        self.status_text = wx.StaticText(self, label="Ready")
        status_sizer.Add(self.status_text, 0, wx.ALL, 5)

        self.progress_bar = wx.Gauge(self, range=100)
        status_sizer.Add(self.progress_bar, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)

        right_sizer.Add(status_sizer, 0, wx.EXPAND | wx.BOTTOM, 5)

        # Buttons
        btn_sizer = wx.BoxSizer(wx.HORIZONTAL)
        self.action_btn = wx.Button(self, label="Create Planes")
        self.action_btn.SetToolTip("Create the plane pours + via features")
        self.action_btn.Bind(wx.EVT_BUTTON, self._on_action)
        btn_sizer.Add(self.action_btn, 1, wx.RIGHT, 5)

        self.cancel_btn = wx.Button(self, label="Close")
        self.cancel_btn.SetToolTip("Close dialog (or cancel operation if in progress)")
        self.cancel_btn.Bind(wx.EVT_BUTTON, self._on_cancel_or_close)
        btn_sizer.Add(self.cancel_btn, 1)

        right_sizer.Add(btn_sizer, 0, wx.EXPAND)

        main_sizer.Add(right_sizer, 1, wx.EXPAND | wx.ALL, 5)

        self.SetSizer(main_sizer)

    def _on_ask_ai_gnd_via(self):
        """Run find-high-speed-nets headless and fill the GND via distance
        field from its recommendation (issue #39)."""
        from .ai_gui import run_skill_dialog, board_path_for_analysis
        from .ai_backend import ANALYSIS_CONSTRAINT

        board = board_path_for_analysis(self.board_filename)
        if board is None:
            return
        value = run_skill_dialog(
            self, "AI: recommend GND via distance",
            "find-high-speed-nets", os.path.abspath(board),
            ANALYSIS_CONSTRAINT + " After the report, end "
            "your reply with exactly one line of the form "
            "RESULT=<recommended --gnd-via-distance in mm> "
            "(a bare number), e.g. RESULT=2.5",
            intro=f"Running find-high-speed-nets on {os.path.basename(board)} ...\n"
                  "(datasheet lookups; typically a few minutes)",
            # Obey the backend/model/effort selected on the AI tab
            ai_params=self.get_ai_params() if self.get_ai_params else None)
        if value is not None:
            self._apply_gnd_via_recommendation(value)

    def _on_ask_ai_plane_mappings(self):
        """Run recommend-plane-mappings headless and fill the assignment
        list from its recommendation (issue #53)."""
        from .ai_gui import run_skill_dialog, board_path_for_analysis
        from .ai_backend import ANALYSIS_CONSTRAINT

        board = board_path_for_analysis(self.board_filename)
        if board is None:
            return
        value = run_skill_dialog(
            self, "AI: recommend plane mappings",
            "recommend-plane-mappings", os.path.abspath(board),
            ANALYSIS_CONSTRAINT + " After the report, end "
            "your reply with exactly one line of the form "
            "RESULT=<net>:<layer>;<net>|<net>:<layer> "
            "(groups separated by ';', nets sharing a layer joined by '|', exact "
            "net names, one copper layer per group), e.g. RESULT=GND:In1.Cu;VCC:In2.Cu",
            intro=f"Running recommend-plane-mappings on {os.path.basename(board)} ...\n"
                  "(board analysis; typically a few minutes)",
            ai_params=self.get_ai_params() if self.get_ai_params else None)
        if value is not None:
            self._apply_plane_mappings_recommendation(value)

    def _apply_plane_mappings_recommendation(self, value):
        """Validate the AI's RESULT value and fill the assignment list."""
        net_names = {net.name for net in self.pcb_data.nets.values() if net.name}
        copper = self.assignment_panel._get_copper_layers()
        assignments, notes = parse_plane_mappings_result(value, copper, net_names)
        for note in notes:
            if self.append_log:
                self.append_log(f"AI: {note}\n")
        if not assignments:
            if self.append_log:
                self.append_log(f"AI: no usable plane mappings in {value!r}\n")
            return

        existing = self.assignment_panel.get_assignments()
        if existing:
            choice = wx.MessageBox(
                "The assignment list already has entries.\n\n"
                "Yes = replace them with the AI's recommendation\n"
                "No = merge (keep existing, add new ones)",
                "Plane mappings", wx.YES_NO | wx.CANCEL | wx.ICON_QUESTION)
            if choice == wx.CANCEL:
                return
            if choice == wx.NO:
                seen = {(tuple(nets), tuple(layers)) for nets, layers in existing}
                assignments = existing + [
                    (nets, layers) for nets, layers in assignments
                    if (tuple(nets), tuple(layers)) not in seen]
        self.assignment_panel.set_assignments(assignments)
        if self.append_log:
            shown = ", ".join(f"{'|'.join(nets)} -> {'/'.join(layers)}"
                              for nets, layers in assignments)
            self.append_log(f"AI recommended plane mappings: {shown}\n")

    def _apply_gnd_via_recommendation(self, value):
        """Validate the AI's RESULT value and apply it to the GUI controls."""
        try:
            distance = float(value)
        except ValueError:
            if self.append_log:
                self.append_log(f"AI: unusable GND via distance {value!r}\n")
            return
        r = defaults.PARAM_RANGES['gnd_via_distance']
        clamped = max(r['min'], min(r['max'], distance))
        self.create_options.gnd_via_distance.SetValue(clamped)
        self.create_options.add_gnd_vias_check.SetValue(True)
        if self.append_log:
            note = "" if clamped == distance else f" (clamped from {distance})"
            self.append_log(f"AI recommended GND via distance: {clamped} mm{note}; "
                            "enabled 'Add GND vias near signal vias'\n")

    def _on_cancel_or_close(self, event):
        """Handle cancel/close button."""
        if self._routing_thread and self._routing_thread.is_alive():
            self._cancel_requested = True
            self.status_text.SetLabel("Cancelling...")
        else:
            self.GetTopLevelParent().EndModal(wx.ID_CANCEL)

    def _on_action(self, event):
        """Handle action button click."""
        # Validation - assignments required
        assignments = self.assignment_panel.get_assignments()
        if not assignments:
            wx.MessageBox(
                "Please add at least one net \u2192 layer assignment for plane creation.\n\n"
                "Select nets on the left, check target layers, then click 'Add Assignment'.",
                "No Assignments",
                wx.OK | wx.ICON_WARNING
            )
            return

        config = self._build_mode_config()
        config['assignments'] = assignments
        # A Net Clearances File route_planes.py would fail to read is refused
        # before the run, as on the Route and Differential tabs.
        from .swig_gui import net_clearances_file_error
        _ncl_err = net_clearances_file_error(config.get('net_clearances_path'))
        if _ncl_err:
            wx.MessageBox(_ncl_err, "Invalid Net Clearances File",
                          wx.OK | wx.ICON_WARNING)
            return

        # Disable UI
        self.action_btn.Disable()
        self.cancel_btn.SetLabel("Cancel")
        self._cancel_requested = False

        self.status_text.SetLabel("Creating planes...")
        self.progress_bar.Pulse()
        wx.Yield()

        # Run in thread
        import threading
        self._routing_thread = threading.Thread(
            target=self._run_planes_operation,
            args=(config,),
            daemon=True
        )
        self._routing_thread.start()

        # Poll for completion
        self._poll_operation()

    def _build_mode_config(self):
        """Assemble the engine config for a create run.

        The ONE assembly point (the kwarg-parity gate drives this method
        directly, so what it returns IS what the engine call reads -- no
        hand-mirrored dict to drift). Repair mode is GONE (#562): plane
        repair is a default part of every route.py run's plane finalize;
        this tab creates pours + via features only.
        """
        config = self.create_options.get_config()
        config.update(self.get_shared_params() if self.get_shared_params else {})
        return config

    def _run_planes_operation(self, config):
        """Run plane operation in background thread."""
        import sys

        from fab_tiers import set_fab_tier_from_config
        set_fab_tier_from_config(config)
        original_stdout = sys.stdout
        if self.append_log:
            sys.stdout = StdoutRedirector(self.append_log, original_stdout)

        try:
            self._run_create_planes(config)
            # #857: the Design rules line route_planes.py's main prints (the
            # exit code is the CLI's alone).
            from fab_tiers import finish_design_rules
            finish_design_rules(None, 0)

        except Exception as e:
            import traceback
            traceback.print_exc()
            self._operation_result = {'error': str(e)}

        finally:
            sys.stdout = original_stdout

    def _make_progress_callback(self):
        """Engine progress hook (issue #364): marshals engine-thread milestone
        updates onto the UI thread so the status bar / gauge track the plane
        create/repair phases instead of freezing on "Creating planes...".
        The plan executor mirrors status_text/progress_bar into the AI
        tab via _status_source, so it lights up there too."""
        import time as _time

        def on_progress(current, total, label=""):
            wx.CallAfter(self._update_progress, current, total, label)
            # Brief sleep releases the GIL so the main thread can paint the
            # CallAfter update (same pattern as the route tab's callback).
            _time.sleep(0.01)
        return on_progress

    def _update_progress(self, current, total, label):
        """Update progress bar and status text (must run on the UI thread)."""
        if total > 0:
            self.progress_bar.SetRange(100)
            self.progress_bar.SetValue(min(100, int(100 * current / total)))
            self.status_text.SetLabel(f"{label} ({current}/{total})")
        else:
            self.progress_bar.Pulse()  # Indeterminate phase
            self.status_text.SetLabel(label)

    def _apply_status(self, message):
        """Status update for work running ON the UI thread (the apply path).

        _update_progress is marshalled from the engine thread via CallAfter, so
        the main loop paints it. Anything running ON the main thread blocks that
        loop, so a bare SetLabel would not repaint until the work finished --
        leaving the previous phase's label on screen and reading as a hang.
        Guarded: a status update must never break the apply. See
        gui_utils.ui_thread_status for why the repaint is deliberately narrow
        (no Gauge.Pulse) inside an action plugin.
        """
        from .gui_utils import ui_thread_status
        ui_thread_status(getattr(self, 'status_text', None),
                         getattr(self, 'progress_bar', None), message)

    def _run_create_planes(self, config):
        """Run plane creation."""
        # Cleared here; repopulated from create_plane's returned ripped set
        # below (rip_blocker_nets rips signal nets whose original copper must
        # be deleted from the live board before the new/restored copper is
        # applied -- CLI strip-and-replace parity, b2557cd).
        self._ripped_net_ids = []
        # Remember the routed floors so _apply_results_to_board can make the live
        # board's DRC constraints consistent with them (issue #160).
        self._plane_drc_config = dict(config)
        # Start a fresh clearance ledger so a prior operation's fine-pitch
        # clearance doesn't leak into this board's DRC floor.
        import clearance_ledger
        clearance_ledger.reset()
        from route_planes import create_plane
        from add_gnd_vias import add_gnd_vias_to_existing_board
        from routing_config import GridRouteConfig, GridCoord
        from obstacle_map import build_base_obstacle_map

        # Get assignments: each is (nets_list, layers_list)
        assignments = config['assignments']

        # Routing layers for the plane-connection traces. CLI/GUI PARITY:
        # route_planes.py defaults all_layers to ['F.Cu'] + plane_layers +
        # ['B.Cu'] (outer layers + the pour layers) when --layers is omitted, NOT
        # every copper layer. Passing all 6 copper layers (the old GUI behavior)
        # hands the router 2 extra inner layers to thread connection traces
        # through -> different, worse-balanced plane routing than the CLI on the
        # same board. Mirror the CLI default: outer layers + the assignment's
        # plane layers, deduped in order. (#362 plane-parity)
        _plane_layers_in_order = []
        for _nets_list, _layers_list in config['assignments']:
            for _L in _layers_list:
                if _L not in _plane_layers_in_order:
                    _plane_layers_in_order.append(_L)
        _seen = set()
        all_layers = [l for l in (['F.Cu'] + _plane_layers_in_order + ['B.Cu'])
                      if not (l in _seen or _seen.add(l))]
        # The Basic-tab layer costs, one per entry of all_layers BY NAME. They
        # were handed over aligned to the SELECTED layers, which create_plane
        # read positionally against all_layers -- on a 4-layer board the
        # default costs priced the wrong layers and the full-stack append's
        # FORBIDDEN entry for the unrequested inner layer fell off the end.
        from .gui_utils import layer_costs_for_layers
        plane_layer_costs = layer_costs_for_layers(
            config.get('layer_costs_typed'), all_layers,
            config.get('layer_costs_selected_layers') or [],
            list(self.pcb_data.board_info.copper_layers or []))

        total_vias = 0
        total_traces = 0
        total_pads = 0

        # Expand assignments: each net goes on each layer in the assignment
        # e.g., nets=['+3.3V'] layers=['F.Cu', 'In2.Cu'] becomes:
        #   expanded_nets=['+3.3V', '+3.3V'], expanded_layers=['F.Cu', 'In2.Cu']
        # Also build layer_nets dict for multi-net layer handling (the spine split)
        expanded_nets = []
        expanded_layers = []
        layer_nets = {}  # layer -> list of nets on that layer
        for nets_list, layers_list in assignments:
            for layer in layers_list:
                if layer not in layer_nets:
                    layer_nets[layer] = []
                for net in nets_list:
                    expanded_nets.append(net)
                    expanded_layers.append(layer)
                    if net not in layer_nets[layer]:
                        layer_nets[layer].append(net)

        print(f"\nCreating planes for {len(expanded_nets)} net/layer pairs:")
        for net, layer in zip(expanded_nets, expanded_layers):
            print(f"  {net} -> {layer}")
        # Show multi-net layers
        for layer, nets in layer_nets.items():
            if len(nets) > 1:
                print(f"  Multi-net layer {layer}: {', '.join(nets)}")

        if not expanded_nets:
            print("No net/layer assignments to process")
            return

        # Remember which nets this plane op touched, so the post-apply plane
        # copper cleanup (CLI parity) scopes to them (see _apply_results_to_board).
        self._plane_net_names = list(dict.fromkeys(expanded_nets))

        # #439: build net_clearances from the live board so plane taps/vias and
        # ripped-net reroutes honor KiCad's cross-class max(A,B) -- mirrors
        # route_planes.py and the route tab (swig_gui). Passing an explicit map
        # STOPS the engine's internal always-cap auto-read, so honoring classes
        # (Min Clearance override unchecked) actually reaches the router.
        # Checking Min Clearance (== the CLI passing --clearance) caps each class
        # at min(class, clearance); unchecked routes each class in full. The
        # clamp/ceiling params are also threaded so create_plane's OWN internal
        # auto-read (the ripped-net reroute path) honors/caps the same way.
        _plane_clearance = config.get('clearance', defaults.CLEARANCE)
        _plane_clamp = config.get('clamp_netclasses', False)
        _plane_ceiling = _plane_clearance if _plane_clamp else None
        _plane_net_clearances = {}
        plane_error = None      # set if plane creation raises; surfaced to the dialog
        try:
            from .fanout_gui import _get_net_classes_from_board
            from .swig_gui import _get_netclass_parameters
            all_net_to_class, all_class_names = _get_net_classes_from_board()
            class_clearance_cache = {}
            for cname in all_class_names:
                params = _get_netclass_parameters(cname)
                if params:
                    class_clearance_cache[cname] = params.get('clearance', _plane_clearance)
                else:
                    class_clearance_cache[cname] = _plane_clearance
            # #530 decision 2 (mirrors list_nets.net_clearance_map_by_id): a
            # Default-only net takes the run's clearance and gets NO entry.
            for net in self.pcb_data.nets.values():
                cname = all_net_to_class.get(net.name, 'Default')
                if cname == 'Default':
                    continue
                _plane_net_clearances[net.net_id] = class_clearance_cache.get(
                    cname, _plane_clearance)
            if _plane_clamp:
                _plane_net_clearances = {nid: min(clr, _plane_clearance)
                                         for nid, clr in _plane_net_clearances.items()}
        except Exception as e:
            print(f"Warning: Could not get net class clearances: {e}")
            _plane_net_clearances = None
        # route_planes.py --net-clearances FILE (the Advanced tab's Net
        # Clearances File): it replaces the class-derived map, as given, for
        # the plane taps and the GND vias alike.
        from .swig_gui import explicit_net_clearances
        _explicit = explicit_net_clearances(config.get('net_clearances_path'),
                                            self.pcb_data)
        if _explicit is not None:
            _plane_net_clearances = _explicit

        failed_pads = 0
        try:
            (vias, traces, pads_needing, new_vias, new_segments, new_zones,
             failed_pads, ripped_net_ids, reconnect_swap_data,
             reconnect_strips) = create_plane(
                input_file=self.board_filename,
                output_file="",
                net_names=expanded_nets,
                plane_layers=expanded_layers,
                via_size=config.get('via_size', defaults.VIA_SIZE),
                via_drill=config.get('via_drill', defaults.VIA_DRILL),
                track_width=config.get('track_width', defaults.TRACK_WIDTH),
                clearance=config.get('clearance', defaults.CLEARANCE),
                zone_clearance=config.get('zone_clearance'),
                min_thickness=config.get('min_thickness', defaults.PLANE_MIN_THICKNESS),
                thermal_relief=config.get('thermal_relief', False),
                thermal_vias=config.get('thermal_vias', defaults.THERMAL_VIAS),
                stitch_vias=config.get('stitch_vias', False),
                stitch_pitch=config.get('stitch_pitch', defaults.STITCH_PITCH),
                stitch_edge_fence=config.get('stitch_edge_fence', False),
                stitch_fence_pitch=config.get('stitch_fence_pitch'),
                stitch_inset=config.get('stitch_inset'),
                stitch_max_freq=config.get('stitch_max_freq'),
                grid_step=config.get('grid_step', defaults.GRID_STEP),
                hole_to_hole_clearance=config.get('hole_to_hole_clearance', defaults.HOLE_TO_HOLE_CLEARANCE),
                # #424: route_planes.py passes --ripup-blocker-select to
                # create_plane; the shared Basic-tab dropdown reaches the plane
                # engine here (supplied by the planes get_shared_params).
                ripup_blocker_select=config.get('ripup_blocker_select',
                                                defaults.RIPUP_BLOCKER_SELECT),
                # #381 D6: per-layer cost bias from the shared Basic-tab control
                # (route_planes.py passes --layer-costs); None -> engine default.
                layer_costs=plane_layer_costs or None,
                # #381 D6: plane knobs the CLI threads, supplied by the
                # create panel's controls of the same names (each starting at
                # route_planes.py's argparse default).
                voronoi_seed_interval=config.get('voronoi_seed_interval',
                                                 defaults.VORONOI_SEED_INTERVAL),
                plane_max_iterations=config.get('plane_max_iterations', defaults.MAX_ITERATIONS),
                debug_lines=config.get('debug_lines', False),
                add_teardrops=config.get('add_teardrops', False),
                verbose=config.get('verbose', False),
                # Resolution ORDER must match route_planes.py main(): an
                # explicit value wins, else the BOARD's own declared
                # min_copper_edge_clearance, else PLANE_EDGE_CLEARANCE (0.5).
                #
                # The board lookup is the parity-critical middle term. The CLI
                # reads it via board_constraint(input_file,
                # 'min_copper_edge_clearance'); this front reads the same rule
                # off the LIVE board. Skipping it made the GUI inset every pour
                # at 0.5 while the CLI used whatever the board declared, and a
                # different pour OUTLINE is not a cosmetic difference: it
                # changes the exact fill, which feeds the plane-fragility cost
                # field, which re-prices the A* -- measured as 12/8 divergent
                # GND segments and a relocated via on splitflap_driver.
                # (It went unnoticed because that fixture declares no rule and
                # KiCad's default happens to BE 0.5.)
                #
                # PLANE_EDGE_CLEARANCE (0.5), NOT the generic BOARD_EDGE_CLEARANCE
                # (0.0), is the final fallback: using 0.0 let GUI plane pours run
                # to the edge -- a parity gap and a fab concern (#362).
                # `or` (not a plain default): the shared Basic-tab
                # board_edge_clearance is a ROUTING value that defaults to 0.0
                # and gets merged into the plane config, overriding a plain
                # default. (#362)
                board_edge_clearance=(config.get('board_edge_clearance')
                                      or _live_board_edge_clearance()
                                      or defaults.PLANE_EDGE_CLEARANCE),
                all_layers=all_layers,
                dry_run=True,  # Don't write to file, apply via pcbnew
                # Re-route a ripped wide power net at its proper width.
                power_nets=config.get('power_nets'),
                power_nets_widths=config.get('power_nets_widths'),
                # Match signal routing's No-BGA-Zones intent when rerouting
                # ripped nets on a BGA board (issue #88). The route tab's
                # "ALL" means disable every BGA exclusion zone.
                no_bga_zone=(config.get('no_bga_zones_text', '').upper() == 'ALL'),
                pcb_data=self.pcb_data,
                return_results=True,
                layer_nets=layer_nets,
                # #581: from the Basic tab via get_shared_params (explicit;
                # -1 = via-in-pad allowed).
                same_net_pad_clearance=config.get('same_net_pad_clearance', -1.0),
                # The "Skip existing zones" checkbox (route_planes.py
                # --skip-existing-zones), default False like the CLI: a net's
                # pour already on the layer is REPLACED, which the applier
                # carries out on the live board (each returned zone says
                # `replace_existing`). It was hardcoded True, so the GUI could
                # never replay a step that omitted the flag.
                skip_existing_zones=config.get('skip_existing_zones', False),
                net_clearances=_plane_net_clearances,
                clamp_netclasses=_plane_clamp,
                clearance_ceiling=_plane_ceiling,
                progress_callback=self._make_progress_callback(),
                cancel_check=lambda: self._cancel_requested,
            )

            total_vias = vias
            total_traces = traces
            total_pads = pads_needing
            self._new_vias = new_vias
            self._new_segments = new_segments
            self._new_zones = new_zones
            self._ripped_net_ids = ripped_net_ids
            self._reconnect_swap_data = reconnect_swap_data or {}
            # #508 finding 1: input copper the in-memory reconnect's cleanup
            # withdrew from pcb_data -- the applier deletes these individually
            # (the whole-net delete only covers ripped nets).
            self._strip_segments = reconnect_strips or []

            # Add GND return vias if enabled
            if config.get('add_gnd_vias', False):
                try:
                    gnd_via_distance = config.get('gnd_via_distance', defaults.GND_VIA_DISTANCE)
                    gnd_via_net = config.get('gnd_via_net', defaults.GND_VIA_NET)

                    def _gnd_via_edge_clearance():
                        """The board's copper-to-edge rule, mm, pinned UP to the fab
                        copper-to-edge floor exactly as route_planes' CLI pins it
                        (effective_board_edge_clearance, #441) -- a board declaring
                        a sub-fab or 0 edge rule must not get return vias against
                        the milled edge. 0.0 when neither can be read --
                        add_gnd_vias' own bounding-box backstop then still keeps
                        the via inside the outline."""
                        try:
                            import pcbnew as _pcbnew
                            live = (_pcbnew.GetBoard().GetDesignSettings()
                                    .m_CopperEdgeClearance or 0) / 1e6
                        except Exception:
                            live = 0.0
                        try:
                            from fix_kicad_drc_settings import fab_edge_floor
                            return max(live, fab_edge_floor(self.board_filename or None))
                        except Exception:
                            return live

                    # Create config for GND via placement
                    gnd_config = GridRouteConfig(
                        via_size=config.get('via_size', defaults.VIA_SIZE),
                        via_drill=config.get('via_drill', defaults.VIA_DRILL),
                        track_width=config.get('track_width', defaults.TRACK_WIDTH),
                        clearance=config.get('clearance', defaults.CLEARANCE),
                        grid_step=config.get('grid_step', defaults.GRID_STEP),
                        # A THROUGH via must clear copper on EVERY board layer --
                        # NOT `all_layers`, which is the plane step's routing set
                        # (outer + pour layers) and leaves inner signal layers out,
                        # so a return via could land on an inner track. CLI parity
                        # with route_planes main (the bitaxe fix, 5c4a9f8d).
                        layers=list(self.pcb_data.board_info.copper_layers),
                        # Thread the fab hole-to-hole minimum so GND-via placement
                        # enforces real drill spacing (issue #125), not the default.
                        hole_to_hole_clearance=config.get(
                            'hole_to_hole_clearance', defaults.HOLE_TO_HOLE_CLEARANCE),
                        # CLI parity with route_planes main: copper-to-EDGE, so
                        # build_base_obstacle_map populates the static off-board
                        # keep-out (#422) and a return via cannot land outside the
                        # outline. Left unset this carried the 0.0 default and a
                        # GND via was placed 1.40mm beyond the board edge.
                        # Read from the live board's design settings (nm -> mm),
                        # NOT cfg 'board_edge_clearance': that is the plane-zone
                        # inset, a pour aesthetic, not an enforced routing floor
                        # (same reasoning as _run_kicad_oracle_after_apply).
                        board_edge_clearance=_gnd_via_edge_clearance(),
                    )
                    # #498: the board's .kicad_dru per-layer clearance rules, read
                    # from the live board's own project file as create_plane does
                    # above -- CLI parity with route_planes main.
                    from kicad_dru import install_layer_clearances
                    install_layer_clearances(gnd_config, None, self.board_filename,
                                             self.pcb_data)
                    coord = GridCoord(gnd_config.grid_step)

                    # Build obstacle map from PCB data (excluding no nets since we want all obstacles)
                    # CLI parity: price foreign copper at its net class
                    # (the same clamped map the plane step used above).
                    obstacles = build_base_obstacle_map(
                        self.pcb_data, gnd_config, [],
                        net_clearances=_plane_net_clearances)

                    # Add GND vias near existing signal vias
                    gnd_vias = add_gnd_vias_to_existing_board(
                        self.pcb_data,
                        gnd_via_net,
                        gnd_via_distance,
                        gnd_config,
                        obstacles,
                        coord
                    )

                    # Add to new vias list
                    _gnd_dicts = [{
                        'x': gv.x,
                        'y': gv.y,
                        'size': gv.size,
                        'drill': gv.drill,
                        'net_id': gv.net_id,
                        'layers': gv.layers if hasattr(gv, 'layers') else ['F.Cu', 'B.Cu']
                    } for gv in gnd_vias]
                    # #962: the same Type VII stamp route_planes --add-gnd-vias
                    # applies (all new here); the apply loop below writes it
                    # through apply_via_protection.
                    from fab_notes import (via_protection_stamps,
                                           apply_stamps_in_memory,
                                           print_via_protection_record)
                    _st962, _rec962 = via_protection_stamps(_gnd_dicts, [],
                                                            self.pcb_data)
                    apply_stamps_in_memory(_st962)
                    print_via_protection_record(_rec962, "GND return vias")
                    self._new_vias.extend(_gnd_dicts)
                    total_vias += len(gnd_vias)

                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"Error adding GND vias: {e}")

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error creating planes: {e}")
            # SURFACE it. This used to only print, and the result dict below was
            # then built with zeros and no 'error' key -- so a hard failure inside
            # create_plane was indistinguishable from a legitimate no-op, and the
            # traceback went to stdout, which is invisible unless KiCad's scripting
            # console happens to be open. The dialog reported "0 vias, 0 traces"
            # (now "No plane was created") and the user had nothing to act on.
            plane_error = f"{type(e).__name__}: {e}"

        # How many requested pours the ENGINE kept as-is because that net already
        # has a zone on that layer (skip_existing_zones). Without this the dialog
        # cannot distinguish "already there, nothing to do" from a real failure --
        # both arrive as zero new zones. Without the skip the engine pours every
        # requested pair (replacing or out-ranking what is there), so nothing
        # is kept.
        try:
            from kicad_parser import pour_zones
            _have = {(z.net_name, z.layer)
                     for z in pour_zones(getattr(self.pcb_data, 'zones', None))}
            zones_kept = sum(1 for _n, _l in zip(expanded_nets, expanded_layers)
                             if (_n, _l) in _have) \
                if config.get('skip_existing_zones', False) else 0
        except Exception:
            zones_kept = 0

        self._operation_result = {
            'mode': 'create',
            'zones_kept': zones_kept,
            'total_vias': total_vias,
            'total_traces': total_traces,
            'total_pads': total_pads,
            'failed_pads': failed_pads,
            'cancelled': self._cancel_requested,
            'affected_nets': sorted(set(expanded_nets)),
            'config': config,
        }
        if plane_error:
            self._operation_result['error'] = plane_error


    def _poll_operation(self):
        """Poll for operation completion."""
        if self._routing_thread and self._routing_thread.is_alive():
            if self._cancel_requested:
                self.status_text.SetLabel("Cancelling...")
            wx.CallLater(100, self._poll_operation)
        else:
            self._on_operation_complete()

    def _on_operation_complete(self):
        """Handle operation completion."""
        # Button re-enabled AFTER apply (finally): it is the plan executor's
        # busy signal, and error/completion MessageBoxes pump events -- an
        # early enable let the executor start the next step mid-apply.
        try:
            self._on_operation_complete_body()
        finally:
            self.action_btn.Enable()
            self.cancel_btn.SetLabel("Close")

    def _on_operation_complete_body(self):
        self.progress_bar.SetValue(0)

        if self._cancel_requested:
            self._cancel_requested = False
            self.status_text.SetLabel("Cancelled")
            return

        result = getattr(self, '_operation_result', None)
        if not result:
            self.status_text.SetLabel("Operation finished (no result)")
            return

        if 'error' in result:
            self.status_text.SetLabel(f"Error: {result['error']}")
            wx.MessageBox(
                f"Plane operation failed:\n\n{result['error']}",
                "Operation Error",
                wx.OK | wx.ICON_ERROR
            )
            return

        # Apply results to board
        self._apply_results_to_board()
        # The plan executor's "this step produced its result" (gui_utils);
        # every return above this line is a cancel, no result or an error.
        from .gui_utils import mark_plan_step_produced
        mark_plan_step_produced(self)

        # Show completion message. Lead with ZONES: the pour is what this tab
        # produces. Vias/traces are legacy tap counters that are structurally 0
        # now the plane step places no taps (#492/#562), so only mention them
        # when non-zero -- otherwise every successful pour announced "0 and 0".
        zones_added, zones_skipped = getattr(self, '_last_zone_counts', (0, 0))
        nets = result.get('affected_nets') or []
        failed_pads = result.get('failed_pads', 0)

        if zones_added:
            msg = "Plane creation complete!\n\n"
            msg += f"Planes poured: {zones_added} zone(s)"
            msg += f" on {len(nets)} net(s)\n" if nets else "\n"
        else:
            msg = "No plane was created.\n\n"
        replaced = getattr(self, '_last_zones_replaced', 0)
        if replaced:
            msg += (f"Replaced existing: {replaced} zone(s) -- the pour that "
                    f"net already had on that layer, now at this run's "
                    f"settings.\nCheck 'Skip existing zones' to keep such a "
                    f"pour instead.\n")
        kept = zones_skipped + result.get('zones_kept', 0)
        if kept:
            # The usual reason a pour looks like it did nothing. Covers both the
            # engine keeping an existing zone and the apply step declining to
            # duplicate one already on the live board.
            msg += (f"Kept existing: {kept} zone(s) -- that net already has a "
                    f"zone on that layer, so nothing needed pouring.\n"
                    f"Uncheck 'Skip existing zones' to replace it instead.\n")
        for label, key in (("Vias placed", 'total_vias'), ("Traces added", 'total_traces')):
            if result.get(key, 0):
                msg += f"{label}: {result[key]}\n"
        if failed_pads:
            msg += f"Failed pads (no via placed): {failed_pads}\n"

        status = f"Created: {zones_added} zone(s)"
        if replaced:
            status += f", {replaced} replaced"
        if kept:
            status += f", {kept} kept (already present)"
        if failed_pads:
            status += f", {failed_pads} failed"
        self.status_text.SetLabel(status)

        # If any pads failed to get a via, append heuristic suggestions.
        if result.get('failed_pads', 0) > 0:
            try:
                from routing_diagnostics import (
                    suggest_plane_adjustments, format_suggestions_for_dialog)
                suggestions = suggest_plane_adjustments(
                    failed_pads=result.get('failed_pads', 0),
                    total_pads=result.get('total_pads', 0),
                    config=result.get('config', {}))
                block = format_suggestions_for_dialog(suggestions)
                if block:
                    msg += "\n" + block + "\n"
            except Exception as e:
                print(f"Warning: failed to build plane suggestions: {e}")

        msg += "\nUse Edit -> Undo to revert changes."
        # Routing movie (#506): snapshot the board this step just produced,
        # BEFORE the completion popup blocks on the user. No-op unless the
        # Advanced tab's "Make routing movie" box is ticked.
        from .movie_recorder import record_movie_step
        record_movie_step(self, 'planes')

        if getattr(getattr(self, 'GetTopLevelParent', lambda: self)(), '_suppress_completion_popups', False):
            print(msg)  # unattended plan run: no per-step OK dialog
        else:
            wx.MessageBox(msg, "Operation Complete", wx.OK | wx.ICON_INFORMATION)

        # Callback - hand the parent the nets that were just touched so it
        # can invalidate their connectivity cache entries.
        if self.on_planes_complete:
            affected = result.get('affected_nets') or []
            try:
                self.on_planes_complete(affected_nets=affected)
            except TypeError:
                # Older callbacks (no kwarg) - fall back to no-arg call.
                self.on_planes_complete()

        # Refresh net list
        self.net_panel.refresh()

    def _apply_results_to_board(self):
        """Apply operation results to the pcbnew board.

        Delegates under a log tee: the worker's stdout redirect is restored
        before this main-thread handler runs, so without it the zone-add/
        refill/cleanup narration reached the terminal but never the log tab.
        """
        from .gui_utils import redirect_prints_to_log
        with redirect_prints_to_log(self.append_log):
            return self._apply_results_to_board_body()

    def _apply_results_to_board_body(self):
        import pcbnew

        # Reset before the early return below, so the completion message can
        # never report a PREVIOUS run's zone tally.
        self._last_zone_counts = (0, 0)
        self._last_zones_replaced = 0
        board = pcbnew.GetBoard()
        if board is None:
            return

        self._apply_status("Applying plane copper to the board...")

        # Delete the tracks/vias of nets that were ripped to clear a blocked pad
        # repair - their re-routed copper is in _new_segments/_new_vias below, so
        # the old (blocking) copper must go first or it would short the repair.
        # Individually-stripped input copper from the in-memory cleanup
        # (dead-end trims on plane nets that were NOT ripped): positional
        # match, same tolerance style as the route tab's removal loop.
        # Codex P76-M2 & P76-M3: two-phase atomic board apply!
        # Phase 1 validates required locked/free setters on pcbnew objects AND resolves
        # 100% of cleanup strips (using shared kicad_parser.pcbnew_via_type and
        # pcbnew_via_protection_attrs for KiCad 9/10 blind/buried/tenting parity)
        # BEFORE mutating a single item on `board`!
        from .swig_gui import _build_layer_mappings as _gui_strip_lmap
        _plan_name_to_id, _strip_id_to_name = _gui_strip_lmap()
        _active_cu_layers = None
        _binfo_p = getattr(getattr(self, 'pcb_data', None), 'board_info', None)
        _cu_list_p = getattr(_binfo_p, 'copper_layers', None) if _binfo_p is not None else None
        if _cu_list_p:
            _active_cu_layers = set(_cu_list_p)

        def _plan_get_layer_id(layer_name):
            # Codex P78-M5: never silently coerce an unknown or inactive copper layer to F.Cu!
            if not layer_name or layer_name not in _plan_name_to_id:
                raise RuntimeError(f"Unknown copper layer {layer_name!r}; aborting apply without mutating board")
            if _active_cu_layers is not None and layer_name not in _active_cu_layers:
                raise RuntimeError(f"Inactive copper layer {layer_name!r}; aborting apply without mutating board")
            return _plan_name_to_id[layer_name]

        # Codex P77-M5: pre-construct and fully configure ALL replacement vias and
        # tracks in memory BEFORE mutating `board`! If any setter is missing OR raises
        # during configuration, `board` remains 100% untouched.
        _pending_new_vias = list(getattr(self, '_new_vias', None) or [])
        _pending_new_segs = list(getattr(self, '_new_segments', None) or [])
        _prepared_vias = []
        if _pending_new_vias:
            from .gui_utils import apply_via_protection, set_via_layers
            for via_data in _pending_new_vias:
                via = pcbnew.PCB_VIA(board)
                _vx_iu, _vy_iu = mm_to_iu(via_data['x']), mm_to_iu(via_data['y'])
                _vd_iu = mm_to_iu(via_data['drill'])
                _vw_iu = mm_to_iu(via_data['size'])
                _vn_id = via_data['net_id']
                # Codex P81-H2: verify every setter return & getter readback on prepared vias!
                if via.SetPosition(pcbnew.VECTOR2I(_vx_iu, _vy_iu)) is False:
                    raise RuntimeError("PCB_VIA.SetPosition returned False; aborting apply without mutating board")
                if via.SetDrill(_vd_iu) is False:
                    raise RuntimeError("PCB_VIA.SetDrill returned False; aborting apply without mutating board")
                if via.SetWidth(_vw_iu) is False:
                    raise RuntimeError("PCB_VIA.SetWidth returned False; aborting apply without mutating board")
                if via.SetNetCode(_vn_id) is False:
                    raise RuntimeError("PCB_VIA.SetNetCode returned False; aborting apply without mutating board")
                # Codex P79-M7, P80-M6, P81-M5: validate complete via span & via_type using
                # strict `_via_span_strict` semantics + canonicalize through-via outer endpoints!
                _vt_chk = via_data.get('via_type')
                if _vt_chk not in (None, '', 'through', 'blind', 'buried', 'micro'):
                    raise RuntimeError(f"Invalid via_type {_vt_chk!r}; aborting apply without mutating board")
                _vt_norm = str(_vt_chk or 'through').strip() or 'through'
                layers = via_data.get('layers', ['F.Cu', 'B.Cu'])
                if not isinstance(layers, (list, tuple)) or len(layers) < 2:
                    raise RuntimeError(f"Invalid via layer span {layers!r}; aborting apply without mutating board")
                _v_lids = [_plan_get_layer_id(_vl) for _vl in layers]
                _cu_stack = list(getattr(getattr(self, 'pcb_data', None), 'board_info', None).copper_layers or ()) if getattr(getattr(self, 'pcb_data', None), 'board_info', None) else []
                if not _cu_stack:
                    _cu_stack = [n for n, _ in sorted(_plan_name_to_id.items(), key=lambda kv: kv[1])]
                _cu_idx_map = {n: idx for idx, n in enumerate(_cu_stack)}
                if len(set(layers)) != len(layers):
                    raise RuntimeError(f"Duplicate layer in via span {layers!r}; aborting apply without mutating board")
                if any(_vl not in _cu_idx_map for _vl in layers):
                    raise RuntimeError(f"Undeclared copper layer in via span {layers!r}; aborting apply without mutating board")
                _v_idxs = [_cu_idx_map[_vl] for _vl in layers]
                _v_lo, _v_hi = min(_v_idxs), max(_v_idxs)
                _n_cu_stk = len(_cu_stack)
                if len(layers) > 2 and set(layers) != set(_cu_stack[_v_lo:_v_hi + 1]):
                    raise RuntimeError(f"Noncontiguous via layer span {layers!r}; aborting apply without mutating board")
                if _vt_norm == 'through':
                    if _n_cu_stk >= 2 and (_v_lo != 0 or _v_hi != _n_cu_stk - 1):
                        raise RuntimeError(
                            f"Through-via span {layers!r} does not span full copper stack "
                            f"({_cu_stack[0]}..{_cu_stack[-1]}); aborting apply without mutating board"
                        )
                    _v_top_lid = _plan_get_layer_id(_cu_stack[0])
                    _v_bot_lid = _plan_get_layer_id(_cu_stack[-1])
                else:
                    if len(layers) != 2 or _v_idxs[0] >= _v_idxs[1]:
                        raise RuntimeError(
                            f"{_vt_norm} via span {layers!r} must specify exactly 2 canonical top-to-bottom "
                            f"endpoint layers; aborting apply without mutating board"
                        )
                    _spans_full = (_v_lo == 0 and _v_hi == _n_cu_stk - 1)
                    if _vt_norm == 'blind':
                        if _n_cu_stk < 3 or _spans_full or not ((_v_lo == 0) ^ (_v_hi == _n_cu_stk - 1)):
                            raise RuntimeError(
                                f"Blind via span {layers!r} invalid for {_n_cu_stk}-layer stack; aborting apply without mutating board"
                            )
                    elif _vt_norm == 'micro':
                        if _n_cu_stk < 3 or _spans_full or (_v_hi - _v_lo) != 1 or not ((_v_lo == 0) ^ (_v_hi == _n_cu_stk - 1)):
                            raise RuntimeError(
                                f"Microvia span {layers!r} invalid for {_n_cu_stk}-layer stack; aborting apply without mutating board"
                            )
                    elif _vt_norm == 'buried':
                        if _n_cu_stk < 4 or _v_lo <= 0 or _v_hi >= _n_cu_stk - 1:
                            raise RuntimeError(
                                f"Buried via span {layers!r} invalid for {_n_cu_stk}-layer stack; aborting apply without mutating board"
                            )
                    _v_top_lid, _v_bot_lid = _v_lids[0], _v_lids[-1]
                set_via_layers(via, _v_top_lid, _v_bot_lid, _vt_chk, strict=True)
                _v_tattrs = via_data.get('tenting_attrs')
                _v_prot_ok = apply_via_protection(via, _v_tattrs, strict=True)
                if isinstance(_v_tattrs, dict) and any(_vv is not None and str(_vv).strip() for _vv in _v_tattrs.values()):
                    if not _v_prot_ok:
                        raise RuntimeError("apply_via_protection returned False for requested via protection attributes")
                if via_data.get('free'):
                    if not hasattr(via, 'SetIsFree'):
                        raise RuntimeError("pcbnew PCB_VIA lacks SetIsFree required to apply free via(s)")
                    if via.SetIsFree(True) is False:
                        raise RuntimeError("PCB_VIA.SetIsFree returned False; aborting apply without mutating board")
                if via_data.get('locked'):
                    if not hasattr(via, 'SetLocked'):
                        raise RuntimeError("pcbnew PCB_VIA lacks SetLocked required to apply locked via(s)")
                    if via.SetLocked(True) is False:
                        raise RuntimeError("PCB_VIA.SetLocked returned False; aborting apply without mutating board")
                # Readback verification on prepared via (Codex P81-H2)
                if hasattr(via, 'GetPosition'):
                    _gp = via.GetPosition()
                    if (int(_gp.x), int(_gp.y)) != (_vx_iu, _vy_iu):
                        raise RuntimeError(f"Prepared via position mismatch: got ({_gp.x},{_gp.y}), want ({_vx_iu},{_vy_iu})")
                if hasattr(via, 'GetDrill') and int(via.GetDrill()) != _vd_iu:
                    raise RuntimeError(f"Prepared via drill mismatch: got {via.GetDrill()}, want {_vd_iu}")
                if hasattr(via, 'GetFrontWidth'):
                    if int(via.GetFrontWidth()) != _vw_iu:
                        raise RuntimeError(f"Prepared via width mismatch: got {via.GetFrontWidth()}, want {_vw_iu}")
                elif hasattr(via, 'GetWidth') and int(via.GetWidth()) != _vw_iu:
                    raise RuntimeError(f"Prepared via width mismatch: got {via.GetWidth()}, want {_vw_iu}")
                if hasattr(via, 'GetNetCode') and int(via.GetNetCode()) != _vn_id:
                    raise RuntimeError(f"Prepared via net mismatch: got {via.GetNetCode()}, want {_vn_id}")
                if hasattr(via, 'TopLayer') and hasattr(via, 'BottomLayer'):
                    if (int(via.TopLayer()), int(via.BottomLayer())) != (int(_v_top_lid), int(_v_bot_lid)):
                        raise RuntimeError(
                            f"Prepared via ordered layer pair mismatch: got ({via.TopLayer()},{via.BottomLayer()}), "
                            f"want ({_v_top_lid},{_v_bot_lid})"
                        )
                elif _vt_chk in ('blind', 'buried', 'micro'):
                    raise RuntimeError(f"Prepared {_vt_chk} via lacks TopLayer/BottomLayer getters for verification")
                if via_data.get('free') and hasattr(via, 'GetIsFree') and not bool(via.GetIsFree()):
                    raise RuntimeError("Prepared via free flag readback was False")
                if via_data.get('locked') and hasattr(via, 'IsLocked') and not bool(via.IsLocked()):
                    raise RuntimeError("Prepared via locked flag readback was False")
                _prepared_vias.append(via)
        _prepared_tracks = []
        if _pending_new_segs:
            for seg_data in _pending_new_segs:
                start = seg_data['start']
                end = seg_data['end']
                track = pcbnew.PCB_TRACK(board)
                _sx_iu, _sy_iu = mm_to_iu(start[0]), mm_to_iu(start[1])
                _ex_iu, _ey_iu = mm_to_iu(end[0]), mm_to_iu(end[1])
                _tw_iu = mm_to_iu(seg_data['width'])
                _tl_id = _plan_get_layer_id(seg_data['layer'])
                _tn_id = seg_data['net_id']
                if track.SetStart(pcbnew.VECTOR2I(_sx_iu, _sy_iu)) is False:
                    raise RuntimeError("PCB_TRACK.SetStart returned False; aborting apply without mutating board")
                if track.SetEnd(pcbnew.VECTOR2I(_ex_iu, _ey_iu)) is False:
                    raise RuntimeError("PCB_TRACK.SetEnd returned False; aborting apply without mutating board")
                if track.SetWidth(_tw_iu) is False:
                    raise RuntimeError("PCB_TRACK.SetWidth returned False; aborting apply without mutating board")
                if track.SetLayer(_tl_id) is False:
                    raise RuntimeError("PCB_TRACK.SetLayer returned False; aborting apply without mutating board")
                if track.SetNetCode(_tn_id) is False:
                    raise RuntimeError("PCB_TRACK.SetNetCode returned False; aborting apply without mutating board")
                if seg_data.get('locked'):
                    if not hasattr(track, 'SetLocked'):
                        raise RuntimeError("pcbnew PCB_TRACK lacks SetLocked required to apply locked segment(s)")
                    if track.SetLocked(True) is False:
                        raise RuntimeError("PCB_TRACK.SetLocked returned False; aborting apply without mutating board")
                # Readback verification on prepared track (Codex P81-H2)
                if hasattr(track, 'GetStart'):
                    _gs = track.GetStart()
                    if (int(_gs.x), int(_gs.y)) != (_sx_iu, _sy_iu):
                        raise RuntimeError(f"Prepared track start mismatch: got ({_gs.x},{_gs.y}), want ({_sx_iu},{_sy_iu})")
                if hasattr(track, 'GetEnd'):
                    _ge = track.GetEnd()
                    if (int(_ge.x), int(_ge.y)) != (_ex_iu, _ey_iu):
                        raise RuntimeError(f"Prepared track end mismatch: got ({_ge.x},{_ge.y}), want ({_ex_iu},{_ey_iu})")
                if hasattr(track, 'GetWidth') and int(track.GetWidth()) != _tw_iu:
                    raise RuntimeError(f"Prepared track width mismatch: got {track.GetWidth()}, want {_tw_iu}")
                if hasattr(track, 'GetLayer') and int(track.GetLayer()) != _tl_id:
                    raise RuntimeError(f"Prepared track layer mismatch: got {track.GetLayer()}, want {_tl_id}")
                if hasattr(track, 'GetNetCode') and int(track.GetNetCode()) != _tn_id:
                    raise RuntimeError(f"Prepared track net mismatch: got {track.GetNetCode()}, want {_tn_id}")
                if seg_data.get('locked') and hasattr(track, 'IsLocked') and not bool(track.IsLocked()):
                    raise RuntimeError("Prepared track locked flag readback was False")
                _prepared_tracks.append(track)
        strips = getattr(self, '_strip_segments', None) or []
        _matched_strip_items = []
        if strips:
            from collections import Counter as _StripCounter
            import pcbnew as _p
            from kicad_parser import (
                pcbnew_via_type as _kp_pcbnew_via_type,
                pcbnew_via_protection_attrs as _kp_pcbnew_via_prot,
                pcbnew_protection_accessors_usable as _kp_prot_usable,
                via_protection_attrs_from_board_file as _kp_via_specs_from_file,
            )

            _via_specs_memo = []
            def _gui_via_text_specs(_v_it):
                if not _via_specs_memo:
                    try:
                        _via_specs_memo.append(
                            {} if _kp_prot_usable(_v_it)
                            else _kp_via_specs_from_file(board)
                        )
                    except Exception:
                        _via_specs_memo.append({})
                return _via_specs_memo[0]

            def _item_uuid(_it):
                _u = getattr(_it, 'm_Uuid', None)
                if _u is not None and hasattr(_u, 'AsString'):
                    try:
                        return str(_u.AsString() or '')
                    except Exception:
                        pass
                return ''

            def _norm_tent(spec):
                if not isinstance(spec, dict):
                    return ()
                return tuple(sorted((str(k), ' '.join(str(v).split())) for k, v in spec.items() if v is not None and str(v).strip()))

            def _seg_canon(x1, y1, x2, y2, lyr, net_id, w, locked=False):
                a = (round(float(x1), 6), round(float(y1), 6))
                b = (round(float(x2), 6), round(float(y2), 6))
                lo, hi = (a, b) if a <= b else (b, a)
                rw = round(float(w), 6) if w is not None else None
                return ('seg', str(lyr or ''), rw, lo, hi, int(net_id), bool(locked))

            def _via_canon(vx, vy, net_id, vsz, vdr, vtype, vlyrs, locked=False, free=False, tenting=None):
                _vt = str(vtype or 'through').strip() or 'through'
                if _vt not in ('blind', 'buried', 'micro'):
                    _vt = 'through'
                if _vt == 'through':
                    _vl = ('F.Cu', 'B.Cu')
                else:
                    _raw_l = [str(l) for l in (vlyrs or ('F.Cu', 'B.Cu'))]
                    _pair = [_raw_l[0], _raw_l[-1]] if len(_raw_l) >= 2 else _raw_l
                    try:
                        from geometry_utils import _copper_order as _gco
                        if len(_pair) == 2:
                            _pair.sort(key=_gco)
                    except Exception:
                        pass
                    _vl = tuple(_pair)
                return (
                    'via', round(float(vx), 6), round(float(vy), 6), int(net_id),
                    round(float(vsz or 0.0), 6), round(float(vdr or 0.0), 6),
                    _vt, _vl, bool(locked), bool(free), _norm_tent(tenting),
                )

            _target_uuids = {}
            _target_counts = _StripCounter()
            for s in strips:
                _su = (getattr(s, 'uuid', '') or '').strip()
                _slk = bool(getattr(s, 'locked', False))
                if hasattr(s, 'start_x'):
                    _k = _seg_canon(
                        s.start_x, s.start_y, s.end_x, s.end_y,
                        getattr(s, 'layer', ''), s.net_id, getattr(s, 'width', None),
                        locked=_slk,
                    )
                else:  # via (Codex P75-M3 & P76-M2: full canonical span/type/size/drill/lock/free/tenting identity!)
                    _k = _via_canon(
                        s.x, s.y, s.net_id,
                        getattr(s, 'size', 0.0), getattr(s, 'drill', 0.0),
                        getattr(s, 'via_type', 'through'),
                        getattr(s, 'layers', None),
                        locked=_slk, free=bool(getattr(s, 'free', False)),
                        tenting=getattr(s, 'tenting_attrs', None),
                    )
                if _su:
                    if _su in _target_uuids:
                        raise RuntimeError(f"Duplicate cleanup strip UUID {_su!r}; aborting apply")
                    _target_uuids[_su] = _k
                else:
                    _target_counts[_k] += 1

            _picked_ids = set()
            for item in list(board.GetTracks()):
                if id(item) in _picked_ids:
                    continue
                _it_locked = bool(item.IsLocked()) if hasattr(item, 'IsLocked') else False
                _it_u = _item_uuid(item).strip()
                _it_cls = item.GetClass() if hasattr(item, 'GetClass') else None
                _it_type = item.Type() if hasattr(item, 'Type') else None
                _is_via = (_it_type == getattr(_p, 'PCB_VIA_T', object())) or (_it_cls == 'PCB_VIA')
                _is_arc = (_it_type == getattr(_p, 'PCB_ARC_T', object())) or (_it_cls == 'PCB_ARC')
                _is_track = (
                    (not _is_via) and (not _is_arc) and (
                        (_it_cls == 'PCB_TRACK')
                        or (_it_cls is None and _it_type == getattr(_p, 'PCB_TRACK_T', object()))
                        or (_it_cls is None and not hasattr(_p, 'PCB_TRACK_T') and not hasattr(item, 'GetMid'))
                    )
                )
                if _is_via:
                    _it_tl = _strip_id_to_name.get(item.TopLayer(), 'F.Cu') if hasattr(item, 'TopLayer') else 'F.Cu'
                    _it_bl = _strip_id_to_name.get(item.BottomLayer(), 'B.Cu') if hasattr(item, 'BottomLayer') else 'B.Cu'
                    _it_free = bool(item.GetIsFree()) if hasattr(item, 'GetIsFree') else False
                    _it_tent = _kp_pcbnew_via_prot(item, _gui_via_text_specs(item))
                    # Codex P77-M5: match kicad_parser.pcbnew_track_copper (GetFrontWidth first!)
                    try:
                        _it_vw = item.GetFrontWidth()
                    except Exception:
                        _it_vw = item.GetWidth() if hasattr(item, 'GetWidth') else 0
                    _k = _via_canon(
                        _p.ToMM(item.GetPosition().x), _p.ToMM(item.GetPosition().y),
                        item.GetNetCode(),
                        _p.ToMM(_it_vw),
                        _p.ToMM(item.GetDrill()) if hasattr(item, 'GetDrill') else 0.0,
                        _kp_pcbnew_via_type(item), [_it_tl, _it_bl],
                        locked=_it_locked, free=_it_free, tenting=_it_tent,
                    )
                    _k_any_w = None
                elif _is_track:
                    _lyr_name = (
                        _strip_id_to_name.get(item.GetLayer(), '')
                        or (board.GetLayerName(item.GetLayer()) if hasattr(board, 'GetLayerName') else '')
                    ) if hasattr(item, 'GetLayer') else ''
                    _w_mm = _p.ToMM(item.GetWidth()) if hasattr(item, 'GetWidth') else None
                    _k = _seg_canon(
                        _p.ToMM(item.GetStart().x), _p.ToMM(item.GetStart().y),
                        _p.ToMM(item.GetEnd().x), _p.ToMM(item.GetEnd().y),
                        _lyr_name, item.GetNetCode(), _w_mm, locked=_it_locked,
                    )
                    _k_any_w = ('seg', _k[1], None, _k[3], _k[4], _k[5], _k[6])
                else:
                    # Codex P77-H7: never match PCB_ARC or unknown items as straight segments!
                    continue
                if _it_u and _it_u in _target_uuids:
                    if _target_uuids[_it_u] == _k:
                        _target_uuids.pop(_it_u, None)
                        _picked_ids.add(id(item))
                        _matched_strip_items.append(item)
                    continue
                if not _target_counts:
                    continue
                _hit = _k if _target_counts.get(_k, 0) > 0 else (
                    _k_any_w if (_k_any_w is not None and _target_counts.get(_k_any_w, 0) > 0) else None
                )
                if _hit is not None:
                    _target_counts[_hit] -= 1
                    _picked_ids.add(id(item))
                    _matched_strip_items.append(item)
            if _target_uuids or sum(_target_counts.values()) > 0:
                raise RuntimeError(
                    f"Unmatched cleanup strip target(s) on live board "
                    f"(uuids={len(_target_uuids)}, anon={sum(_target_counts.values())}); "
                    f"aborting apply without mutating board"
                )
        # Phase 2 (Codex P78-H6, P79-H2, P79-H3, P79-M6): single atomic mutation
        # transaction using stable native-item identity (KIID + canonical geometry,
        # NEVER Python wrapper `id()`/`is`!), journaling board + footprint graphics,
        # cleanup strips, ripped nets, reconnect swaps (aborting on failure!), and
        # additions, and verifying post-rollback board multiset against pre-tx snapshot!
        from collections import Counter as _TxCounter

        def _tx_uuid(_it):
            _u = getattr(_it, 'm_Uuid', None)
            if _u is not None and hasattr(_u, 'AsString'):
                try:
                    return str(_u.AsString() or '').strip()
                except Exception:
                    pass
            return ''

        from kicad_parser import (
            pcbnew_via_protection_attrs as _tx_pcbnew_via_prot,
            pcbnew_protection_accessors_usable as _tx_prot_usable,
            via_protection_attrs_from_board_file as _tx_via_specs_from_file,
        )
        _tx_text_specs_cache = [None]

        def _tx_via_text_specs(_v_it):
            if _tx_prot_usable(_v_it):
                return None
            if _tx_text_specs_cache[0] is None:
                _tx_text_specs_cache[0] = _tx_via_specs_from_file(board)
            return _tx_text_specs_cache[0]

        def _tx_norm_prot(_ta):
            if not _ta:
                return ()
            if isinstance(_ta, dict):
                return tuple(sorted(
                    (str(k), ' '.join(str(v).split()))
                    for k, v in _ta.items() if v is not None and str(v).strip()
                ))
            return (str(_ta),)

        def _tx_item_key(_it):
            _u = _tx_uuid(_it)
            _cls = _it.GetClass() if hasattr(_it, 'GetClass') else None
            _typ = _it.Type() if hasattr(_it, 'Type') else None
            _is_v = (_typ == getattr(pcbnew, 'PCB_VIA_T', object())) or (_cls == 'PCB_VIA')
            _is_a = (_typ == getattr(pcbnew, 'PCB_ARC_T', object())) or (_cls == 'PCB_ARC')
            _net = int(_it.GetNetCode()) if hasattr(_it, 'GetNetCode') else 0
            _lk = bool(_it.IsLocked()) if hasattr(_it, 'IsLocked') else False
            if _is_v:
                _pos = _it.GetPosition()
                try:
                    _vw = _it.GetFrontWidth()
                except Exception:
                    _vw = _it.GetWidth() if hasattr(_it, 'GetWidth') else 0
                _dr = _it.GetDrill() if hasattr(_it, 'GetDrill') else 0
                _tl = _it.TopLayer() if hasattr(_it, 'TopLayer') else 0
                _bl = _it.BottomLayer() if hasattr(_it, 'BottomLayer') else 0
                _vt = _it.GetViaType() if hasattr(_it, 'GetViaType') else 0
                _fr = bool(_it.GetIsFree()) if hasattr(_it, 'GetIsFree') else False
                # Codex P80-H3: include full via protection attributes (both parsed spec
                # AND raw integer mode getters) in stable identity!
                _prot = _tx_norm_prot(_tx_pcbnew_via_prot(_it, _tx_via_text_specs(_it)))
                _raw_prot = []
                for _gname in (
                    'GetFrontTentingMode', 'GetBackTentingMode',
                    'GetFrontCoveringMode', 'GetBackCoveringMode',
                    'GetFrontPluggingMode', 'GetBackPluggingMode',
                    'GetCappingMode', 'GetFillingMode',
                ):
                    _gv = None
                    if hasattr(_it, _gname):
                        try:
                            _cand_gv = getattr(_it, _gname)()
                            if isinstance(_cand_gv, int):
                                _gv = _cand_gv
                        except Exception:
                            pass
                    _raw_prot.append(_gv)
                return ('via', _u, int(_pos.x), int(_pos.y), _net, int(_vw), int(_dr), int(_tl), int(_bl), int(_vt), _lk, _fr, _prot, tuple(_raw_prot))
            if _is_a:
                _s = _it.GetStart(); _m = _it.GetMid(); _e = _it.GetEnd()
                _w = int(_it.GetWidth()) if hasattr(_it, 'GetWidth') else 0
                _l = int(_it.GetLayer()) if hasattr(_it, 'GetLayer') else 0
                return ('arc', _u, (int(_s.x), int(_s.y)), (int(_m.x), int(_m.y)), (int(_e.x), int(_e.y)), _net, _w, _l, _lk)
            _s = _it.GetStart(); _e = _it.GetEnd()
            _p0 = (int(_s.x), int(_s.y)); _p1 = (int(_e.x), int(_e.y))
            _w = int(_it.GetWidth()) if hasattr(_it, 'GetWidth') else 0
            _l = int(_it.GetLayer()) if hasattr(_it, 'GetLayer') else 0
            return ('track', _u, min(_p0, _p1), max(_p0, _p1), _net, _w, _l, _lk)

        _pre_tx_tracks = list(board.GetTracks())
        _pre_tx_multiset = _TxCounter(_tx_item_key(_t) for _t in _pre_tx_tracks)
        ripped = set(getattr(self, '_ripped_net_ids', None) or [])
        _strip_key_rem = _TxCounter(_tx_item_key(_it) for _it in _matched_strip_items)
        _ripped_items = []
        if ripped:
            for item in _pre_tx_tracks:
                _ik = _tx_item_key(item)
                if _strip_key_rem[_ik] > 0:
                    _strip_key_rem[_ik] -= 1
                    continue
                if item.GetNetCode() in ripped:
                    _ripped_items.append(item)

        # Codex P80-H3: reject prepared copper whose non-empty KIID collides with a
        # surviving pre-tx item or another prepared item BEFORE mutating the board!
        _planned_rem_keys = _TxCounter(_tx_item_key(_it) for _it in (_matched_strip_items + _ripped_items))
        _surv_pre_multiset = _pre_tx_multiset - _planned_rem_keys
        _surv_pre_uuids = {k[1].lower() for k, c in _surv_pre_multiset.items() if c > 0 and k[1]}
        _prep_uuids_seen = set()
        for _pi, _pd in list(zip(_prepared_vias, _pending_new_vias or ())) + list(zip(_prepared_tracks, _pending_new_segs or ())):
            _du = (str(_pd.get('uuid') or '').strip().lower() if isinstance(_pd, dict) else '')
            _wu = _tx_uuid(_pi).lower()
            for _pu in ({_du, _wu} - {''}):
                if _pu in _surv_pre_uuids or _pu in _prep_uuids_seen:
                    raise RuntimeError(
                        f"Prepared copper reuses existing or duplicate UUID {_pu!r}; "
                        f"aborting apply without mutating board"
                    )
                _prep_uuids_seen.add(_pu)

        # Codex P79-M6 & P80-M5: snapshot BOTH board-level drawings AND footprint
        # graphical items strictly BEFORE mutating the board (never swallow snapshot errors)!
        _gfx_orig_layers = []
        if hasattr(board, 'GetDrawings'):
            for _drw in list(board.GetDrawings()):
                if hasattr(_drw, 'GetLayer') and hasattr(_drw, 'SetLayer'):
                    _gfx_orig_layers.append((_drw, _drw.GetLayer()))
        if hasattr(board, 'GetFootprints'):
            for _fp_g in list(board.GetFootprints()):
                if hasattr(_fp_g, 'GraphicalItems'):
                    for _gi in list(_fp_g.GraphicalItems()):
                        if hasattr(_gi, 'GetLayer') and hasattr(_gi, 'SetLayer'):
                            _gfx_orig_layers.append((_gi, _gi.GetLayer()))

        from .swig_gui import _build_layer_mappings
        name_to_id, id_to_name = _build_layer_mappings()

        def get_layer_id(layer_name):
            return name_to_id.get(layer_name, pcbnew.F_Cu)

        def _canon_ring_iu(_iu_pts):
            _q = []
            for _pt in _iu_pts:
                _xy = (int(_pt[0]), int(_pt[1]))
                if not _q or _q[-1] != _xy:
                    _q.append(_xy)
            if len(_q) > 1 and _q[-1] == _q[0]:
                _q.pop()
            if not _q:
                return ()
            def _rot_min(_seq):
                _mi = min(range(len(_seq)), key=lambda _i: _seq[_i])
                return tuple(_seq[_mi:] + _seq[:_mi])
            return min(_rot_min(_q), _rot_min(list(reversed(_q))))

        def _validate_and_canon_poly_mm(_pts, _label):
            import math as _zm
            _raw = list(_pts or ())
            if len(_raw) < 3:
                raise RuntimeError(f"{_label} has <3 polygon points; aborting apply without mutating board")
            _iu = []
            for _pt in _raw:
                if not isinstance(_pt, (tuple, list)) or len(_pt) != 2:
                    raise RuntimeError(f"{_label} has malformed polygon point {_pt!r}; aborting apply without mutating board")
                _x, _y = _pt[0], _pt[1]
                if (isinstance(_x, bool) or isinstance(_y, bool)
                        or not isinstance(_x, (int, float)) or not isinstance(_y, (int, float))
                        or not (_zm.isfinite(_x) and _zm.isfinite(_y))):
                    raise RuntimeError(f"{_label} has non-finite polygon coordinate {_pt!r}; aborting apply without mutating board")
                _xy = (int(mm_to_iu(_x)), int(mm_to_iu(_y)))
                if not _iu or _iu[-1] != _xy:
                    _iu.append(_xy)
            if len(_iu) > 1 and _iu[-1] == _iu[0]:
                _iu.pop()
            if len(_iu) < 3 or len(set(_iu)) < 3:
                raise RuntimeError(f"{_label} has degenerate polygon (<3 distinct vertices); aborting apply without mutating board")
            if len(set(_iu)) != len(_iu):
                raise RuntimeError(f"{_label} has self-touching repeated vertex; aborting apply without mutating board")
            _area2 = 0
            _n_iu = len(_iu)
            for _i in range(_n_iu):
                _x0, _y0 = _iu[_i]
                _x1, _y1 = _iu[(_i + 1) % _n_iu]
                _area2 += _x0 * _y1 - _x1 * _y0
            if abs(_area2) == 0:
                raise RuntimeError(f"{_label} has zero-area degenerate polygon; aborting apply without mutating board")
            # Codex P84-L2: exact integer simple-polygon self-intersection check!
            def _ori(_a, _b, _c):
                _v = (_b[0] - _a[0]) * (_c[1] - _a[1]) - (_b[1] - _a[1]) * (_c[0] - _a[0])
                return 1 if _v > 0 else (-1 if _v < 0 else 0)
            def _on_seg(_a, _b, _p):
                return (min(_a[0], _b[0]) <= _p[0] <= max(_a[0], _b[0])
                        and min(_a[1], _b[1]) <= _p[1] <= max(_a[1], _b[1]))
            def _segs_hit(_a, _b, _c, _d):
                _o1 = _ori(_a, _b, _c); _o2 = _ori(_a, _b, _d)
                _o3 = _ori(_c, _d, _a); _o4 = _ori(_c, _d, _b)
                if _o1 != _o2 and _o3 != _o4:
                    return True
                if _o1 == 0 and _on_seg(_a, _b, _c): return True
                if _o2 == 0 and _on_seg(_a, _b, _d): return True
                if _o3 == 0 and _on_seg(_c, _d, _a): return True
                if _o4 == 0 and _on_seg(_c, _d, _b): return True
                return False
            for _i in range(_n_iu):
                _a = _iu[_i]; _b = _iu[(_i + 1) % _n_iu]
                for _j in range(_i + 2, _n_iu):
                    if _i == 0 and _j == _n_iu - 1:
                        continue
                    _c = _iu[_j]; _d = _iu[(_j + 1) % _n_iu]
                    if _segs_hit(_a, _b, _c, _d):
                        raise RuntimeError(f"{_label} has self-intersecting polygon; aborting apply without mutating board")
            return _canon_ring_iu(_iu)

        def _chain_to_canon_ring_iu(_ch):
            _pts = []
            if hasattr(_ch, 'PointCount'):
                for _pi in range(int(_ch.PointCount())):
                    _p = _ch.CPoint(_pi) if hasattr(_ch, 'CPoint') else _ch.GetPoint(_pi)
                    _pts.append((int(_p.x), int(_p.y)))
            elif isinstance(_ch, (list, tuple)):
                for _p in _ch:
                    if hasattr(_p, 'x') and hasattr(_p, 'y'):
                        _pts.append((int(_p.x), int(_p.y)))
                    else:
                        _pts.append((int(_p[0]), int(_p[1])))
            else:
                return None
            return _canon_ring_iu(_pts)

        def _tx_zone_outline_key(_z):
            # Codex P85-H5: include BOTH exterior rings AND canonical interior holes!
            try:
                _ol = _z.Outline() if hasattr(_z, 'Outline') else None
            except Exception:
                return None
            if _ol is None:
                return None
            def _extract_holes_for_idx(_ol_obj, _oi):
                # Codex P86-M2: unified hole extraction shared across OutlineCount and
                # fallback representations; positive HoleCount without Hole/CHole or
                # HasHoles() without readable holes fails closed (returns None)!
                _holes_out = []
                _got_via_api = False
                if hasattr(_ol_obj, 'HoleCount'):
                    _hc = int(_ol_obj.HoleCount(_oi))
                    if _hc > 0:
                        if not (hasattr(_ol_obj, 'CHole') or hasattr(_ol_obj, 'Hole')):
                            return None
                        for _hi in range(_hc):
                            _hch = _ol_obj.CHole(_oi, _hi) if hasattr(_ol_obj, 'CHole') else _ol_obj.Hole(_oi, _hi)
                            _hr = _chain_to_canon_ring_iu(_hch)
                            if _hr is None:
                                return None
                            _holes_out.append(_hr)
                        _got_via_api = True
                if not _got_via_api and (hasattr(_ol_obj, '_holes') or hasattr(_ol_obj, 'holes')):
                    _rh = getattr(_ol_obj, '_holes', None) if hasattr(_ol_obj, '_holes') else getattr(_ol_obj, 'holes', None)
                    _hseq = None
                    if isinstance(_rh, dict):
                        _hseq = _rh.get(_oi, ())
                    elif isinstance(_rh, (list, tuple)):
                        if _rh and isinstance(_rh[0], (list, tuple)) and _rh[0] and isinstance(_rh[0][0], (list, tuple)):
                            _hseq = _rh[_oi] if _oi < len(_rh) else ()
                        elif _oi == 0:
                            _hseq = _rh
                        else:
                            _hseq = ()
                    elif _rh:
                        return None
                    for _h in (_hseq or ()):
                        _hr = _chain_to_canon_ring_iu(_h)
                        if _hr is None:
                            return None
                        _holes_out.append(_hr)
                return tuple(sorted(_holes_out))

            try:
                if hasattr(_ol, 'OutlineCount') and hasattr(_ol, 'Outline'):
                    _entries = []
                    _ocnt = int(_ol.OutlineCount())
                    _any_holes = False
                    for _oi in range(_ocnt):
                        _ext = _chain_to_canon_ring_iu(_ol.Outline(_oi))
                        if _ext is None:
                            return None
                        _ht = _extract_holes_for_idx(_ol, _oi)
                        if _ht is None:
                            return None
                        if _ht:
                            _any_holes = True
                        _entries.append((_ext, _ht))
                    if not _any_holes and hasattr(_ol, 'HasHoles') and bool(_ol.HasHoles()):
                        return None
                    return tuple(sorted(_entries))
                if hasattr(_ol, '_pts') or hasattr(_ol, 'points'):
                    _raw_pts = getattr(_ol, '_pts', None) if hasattr(_ol, '_pts') else getattr(_ol, 'points', None)
                    _ext = _canon_ring_iu(_raw_pts or ())
                    _ht = _extract_holes_for_idx(_ol, 0)
                    if _ht is None:
                        return None
                    if not _ht and hasattr(_ol, 'HasHoles') and bool(_ol.HasHoles()):
                        return None
                    return ((_ext, _ht),)
            except Exception:
                return None
            return None

        def _populate_and_verify_outline(_zone, _pts_mm, _want_canon, _label):
            # Codex P85-M5: check NewOutline()/Append() returns AND verify completed
            # outline readback before entering Phase 2 so empty outlines can NEVER commit!
            _ol = _zone.Outline()
            if _ol is None:
                raise RuntimeError(f"{_label} Outline() returned None; aborting apply without mutating board")
            if _ol.NewOutline() is False:
                raise RuntimeError(f"{_label} Outline.NewOutline() returned False; aborting apply without mutating board")
            for _x, _y in _pts_mm:
                if _ol.Append(mm_to_iu(_x), mm_to_iu(_y)) is False:
                    raise RuntimeError(f"{_label} Outline.Append returned False; aborting apply without mutating board")
            _got_ol = _tx_zone_outline_key(_zone)
            if _got_ol != ((_want_canon, ()),):
                raise RuntimeError(
                    f"{_label} outline readback mismatch (got {_got_ol!r}, want {((_want_canon, ()),)!r}); "
                    f"aborting apply without mutating board"
                )

        def _tx_zone_ra_flags(_z):
            def _rb(_names):
                for _nm in _names:
                    if hasattr(_z, _nm):
                        try:
                            return bool(getattr(_z, _nm)())
                        except Exception:
                            return None
                return None
            return (
                _rb(('GetDoNotAllowCopperPour', 'GetDoNotAllowZoneFills')),
                _rb(('GetDoNotAllowTracks',)),
                _rb(('GetDoNotAllowVias',)),
                _rb(('GetDoNotAllowPads',)),
                _rb(('GetDoNotAllowFootprints',)),
            )

        def _tx_zone_key(_z):
            _zu = _tx_uuid(_z)
            _is_ra = False
            try:
                _is_ra = bool(_z.GetIsRuleArea()) if hasattr(_z, 'GetIsRuleArea') else False
            except Exception:
                pass
            _zn = ''
            try:
                _zn = str(_z.GetZoneName() or '') if hasattr(_z, 'GetZoneName') else ''
            except Exception:
                pass
            _znc = None
            try:
                if hasattr(_z, 'GetNetCode'):
                    _znc = int(_z.GetNetCode())
            except Exception:
                pass
            _znn = ''
            try:
                if hasattr(_z, 'GetNet') and _z.GetNet() is not None:
                    _znn = str(_z.GetNet().GetNetname() or '')
            except Exception:
                pass
            _zlyrs = ()
            try:
                if hasattr(_z, 'GetLayerSet'):
                    _zlyrs = tuple(sorted(int(l) for l in _z.GetLayerSet().Seq()))
                elif hasattr(_z, 'GetLayer'):
                    _zlyrs = (int(_z.GetLayer()),)
            except Exception:
                try:
                    _zlyrs = (int(_z.GetLayer()),) if hasattr(_z, 'GetLayer') else ()
                except Exception:
                    _zlyrs = ()
            # Codex P83-H6: include canonical outline geometry and rule-area prohibition
            # flags in zone transaction identity so distinct anonymous zones NEVER collide!
            _zol = _tx_zone_outline_key(_z)
            _zra = _tx_zone_ra_flags(_z) if _is_ra else ()
            return ('zone', _zu, _is_ra, _zn, _znc, _znn, _zlyrs, _zol, _zra)

        # Codex P81-H4, P82-H1, P82-H2, P82-H3: pre-construct and validate ALL new/replacement
        # copper pours & keepout zones in Phase 1 BEFORE mutating any copper or removing any zone!
        _zones_to_remove = []
        _prepared_keepout_zones = []
        _prepared_pour_zones = []
        zones_skipped = 0
        zones_replaced = 0
        _pending_new_zones = list(getattr(self, '_new_zones', None) or ())
        _pre_tx_zones = list(board.Zones()) if hasattr(board, 'Zones') else []
        _pre_tx_zone_multiset = _TxCounter(_tx_zone_key(_z) for _z in _pre_tx_zones)
        if _pending_new_zones:
            existing_zone_keys = set()
            replaceable = {}
            unreadable_layer_keys = set()
            for existing_zone in _pre_tx_zones:
                try:
                    if existing_zone.GetIsRuleArea():
                        continue
                    if existing_zone.IsTeardropArea():
                        continue
                except Exception:
                    pass
                try:
                    existing_net = existing_zone.GetNet().GetNetname()
                except Exception:
                    existing_net = ''
                try:
                    existing_layer = id_to_name.get(existing_zone.GetLayer(), '')
                except Exception:
                    existing_layer = ''
                existing_zone_keys.add((existing_net, existing_layer))
                # Codex P82-H2: NEVER treat a zone whose GetLayerSet() raised as single-layer!
                _span = None
                if hasattr(existing_zone, 'GetLayerSet'):
                    try:
                        _span = [id_to_name.get(l, '') for l in existing_zone.GetLayerSet().Seq()]
                    except Exception:
                        unreadable_layer_keys.add((existing_net, existing_layer))
                        continue
                else:
                    _span = [existing_layer]
                if len(_span) == 1 and _span[0]:
                    replaceable.setdefault((existing_net, _span[0]), []).append(existing_zone)

            # Codex P83-M3: only existing RULE AREAS (NEVER ordinary copper pours!) can
            # satisfy a requested keepout by equivalence!
            _existing_keepouts = []
            for existing_zone in _pre_tx_zones:
                try:
                    if not existing_zone.GetIsRuleArea():
                        continue
                except Exception:
                    continue
                _ek_name = ''
                try:
                    _ek_name = str(existing_zone.GetZoneName() or '')
                except Exception:
                    pass
                _ek_lids = None
                try:
                    if hasattr(existing_zone, 'GetLayerSet'):
                        _ek_lids = {int(l) for l in existing_zone.GetLayerSet().Seq()}
                    elif hasattr(existing_zone, 'GetLayer'):
                        _ek_lids = {int(existing_zone.GetLayer())}
                except Exception:
                    _ek_lids = None
                _ek_flags = _tx_zone_ra_flags(existing_zone)
                _ek_ol = _tx_zone_outline_key(existing_zone)
                _existing_keepouts.append((_ek_name, _ek_lids, _ek_flags, _ek_ol))

            _staged_pour_sigs = set()
            _staged_keepout_sigs = set()
            for zone_data in _pending_new_zones:
                if zone_data.get('keepout'):
                    # Codex P82-H3, P83-M3, P83-L1: validate keepout layers & non-degenerate
                    # polygon, check equivalence only against existing rule areas, and verify
                    # rule-area status, layer set, and prohibition flags via getters!
                    kname = zone_data.get('name', '')
                    _k_layers = list(zone_data.get('layers') or ())
                    if not _k_layers:
                        raise RuntimeError(f"Keepout zone {kname!r} has empty layers; aborting apply without mutating board")
                    _k_lids = [_plan_get_layer_id(lname) for lname in _k_layers]
                    _k_lids_set = {int(l) for l in _k_lids}
                    _k_pts = list(zone_data.get('polygon_points') or ())
                    _k_canon = _validate_and_canon_poly_mm(_k_pts, f"Keepout zone {kname!r}")
                    _k_sig = (kname, tuple(sorted(_k_lids_set)), _k_canon)
                    if _k_sig in _staged_keepout_sigs:
                        raise RuntimeError(
                            f"Duplicate equivalent keepout zone request {kname!r}; aborting apply without mutating board"
                        )
                    # Codex P84-H7: require AFFIRMATIVE proof of equivalent outline, layers,
                    # AND pour/track/via prohibition flags before skipping a requested keepout!
                    _matched_existing_ko = False
                    if kname:
                        for _ek_name, _ek_lids, _ek_flags, _ek_ol in _existing_keepouts:
                            if _ek_name != kname:
                                continue
                            if _ek_lids is None or not _k_lids_set.issubset(_ek_lids):
                                continue
                            if _ek_flags[0] is not True or _ek_flags[1] is not False or _ek_flags[2] is not False:
                                continue
                            if _ek_ol is None or _ek_ol != ((_k_canon, ()),):
                                continue
                            _matched_existing_ko = True
                            break
                    if _matched_existing_ko:
                        zones_skipped += 1
                        continue
                    zone = pcbnew.ZONE(board)
                    if zone.SetIsRuleArea(True) is False:
                        raise RuntimeError(f"Keepout zone {kname!r} SetIsRuleArea(True) returned False")
                    _cp_setter = (getattr(zone, 'SetDoNotAllowCopperPour', None)
                                  or getattr(zone, 'SetDoNotAllowZoneFills', None))
                    if _cp_setter is None:
                        raise RuntimeError(f"Keepout zone {kname!r} lacks SetDoNotAllowCopperPour/SetDoNotAllowZoneFills")
                    if _cp_setter(True) is False:
                        raise RuntimeError(f"Keepout zone {kname!r} pour-prohibition setter returned False")
                    if zone.SetDoNotAllowTracks(False) is False:
                        raise RuntimeError(f"Keepout zone {kname!r} SetDoNotAllowTracks(False) returned False")
                    if zone.SetDoNotAllowVias(False) is False:
                        raise RuntimeError(f"Keepout zone {kname!r} SetDoNotAllowVias(False) returned False")
                    try:
                        zone.SetDoNotAllowPads(False)
                        zone.SetDoNotAllowFootprints(False)
                    except AttributeError:
                        pass
                    if kname:
                        if zone.SetZoneName(kname) is False:
                            raise RuntimeError(f"Keepout zone {kname!r} SetZoneName returned False")
                    lset = pcbnew.LSET()
                    for lid in _k_lids:
                        try:
                            lset.AddLayer(lid)
                        except AttributeError:
                            lset.addLayer(lid)
                    if zone.SetLayerSet(lset) is False:
                        raise RuntimeError(f"Keepout zone {kname!r} SetLayerSet returned False")
                    # Codex P83-M3: readback-verify rule-area flag, layer set, and prohibition flags!
                    if not hasattr(zone, 'GetIsRuleArea') or not bool(zone.GetIsRuleArea()):
                        raise RuntimeError(f"Keepout zone {kname!r} GetIsRuleArea() readback was not True")
                    if not hasattr(zone, 'GetLayerSet'):
                        raise RuntimeError(f"Keepout zone {kname!r} lacks GetLayerSet() for readback verification")
                    _got_klids = {int(l) for l in zone.GetLayerSet().Seq()}
                    if _got_klids != _k_lids_set:
                        raise RuntimeError(
                            f"Keepout zone {kname!r} layer set readback mismatch: got {sorted(_got_klids)}, want {sorted(_k_lids_set)}"
                        )
                    _cp_getter = (getattr(zone, 'GetDoNotAllowCopperPour', None)
                                  or getattr(zone, 'GetDoNotAllowZoneFills', None))
                    if _cp_getter is not None and not bool(_cp_getter()):
                        raise RuntimeError(f"Keepout zone {kname!r} pour-prohibition readback was False")
                    if hasattr(zone, 'GetDoNotAllowTracks') and bool(zone.GetDoNotAllowTracks()):
                        raise RuntimeError(f"Keepout zone {kname!r} GetDoNotAllowTracks() readback was True")
                    if hasattr(zone, 'GetDoNotAllowVias') and bool(zone.GetDoNotAllowVias()):
                        raise RuntimeError(f"Keepout zone {kname!r} GetDoNotAllowVias() readback was True")
                    if kname and hasattr(zone, 'GetZoneName') and str(zone.GetZoneName() or '') != kname:
                        raise RuntimeError(
                            f"Keepout zone name readback mismatch: got {zone.GetZoneName()!r}, want {kname!r}"
                        )
                    _populate_and_verify_outline(zone, _k_pts, _k_canon, f"Keepout zone {kname!r}")
                    try:
                        zone.HatchBorder()
                    except Exception:
                        pass
                    # Codex P83-H6 & P84-M5: refuse ANY anonymous zone addition whose transaction
                    # key collides with an existing surviving zone (indistinguishable under fresh wrappers)!
                    if not _tx_uuid(zone) and _pre_tx_zone_multiset[_tx_zone_key(zone)] > 0:
                        raise RuntimeError(
                            f"Keepout zone {kname!r} has empty KIID colliding with an existing zone; "
                            f"refusing ambiguous transaction without mutating board"
                        )
                    _staged_keepout_sigs.add(_k_sig)
                    _existing_keepouts.append((kname, _k_lids_set, (True, False, False, False, False), ((_k_canon, ()),)))
                    _prepared_keepout_zones.append(zone)
                    continue

                key = (zone_data.get('net_name', ''), zone_data.get('layer', ''))
                _z_pts = list(zone_data.get('polygon_points') or ())
                _z_canon = _validate_and_canon_poly_mm(_z_pts, f"Zone for '{key[0]}' on {key[1]}")
                _z_sig = (key, _z_canon)
                if _z_sig in _staged_pour_sigs:
                    raise RuntimeError(
                        f"Duplicate equivalent zone request for '{key[0]}' on {key[1]}; aborting apply without mutating board"
                    )
                _staged_pour_sigs.add(_z_sig)

                _z_replaces = []
                if zone_data.get('replace_existing'):
                    if key in unreadable_layer_keys:
                        raise RuntimeError(
                            f"Cannot establish full layer set for existing zone '{key[0]}' on {key[1]}; "
                            f"refusing replacement without mutating board"
                        )
                    if key in replaceable:
                        _z_replaces = list(replaceable.pop(key))
                        existing_zone_keys.discard(key)
                    elif key in existing_zone_keys:
                        raise RuntimeError(
                            f"Existing zone for '{key[0]}' on {key[1]} is not single-layer replaceable; "
                            f"aborting apply without mutating board"
                        )
                elif key in existing_zone_keys:
                    print(f"Skipping new zone for '{key[0]}' on {key[1]} "
                          f"(zone already exists on board)")
                    zones_skipped += 1
                    continue

                _z_lid = _plan_get_layer_id(zone_data['layer'])
                zone = pcbnew.ZONE(board)
                _want_z_net_id = None
                net_name = zone_data.get('net_name')
                if net_name:
                    # Codex P83-H5: for named requests, require successful live FindNet(net_name)
                    # resolution (NEVER fall back to a potentially stale numeric zone_data['net_id']!)
                    # and verify BOTH live net name and net code!
                    try:
                        net_item = board.FindNet(net_name)
                    except Exception as _fne:
                        raise RuntimeError(
                            f"board.FindNet({net_name!r}) failed: {_fne}; aborting apply without mutating board"
                        ) from _fne
                    if not net_item:
                        raise RuntimeError(
                            f"Live board has no net named {net_name!r}; aborting apply without mutating board"
                        )
                    if hasattr(net_item, 'GetNetname'):
                        _resolved_nn = str(net_item.GetNetname() or '')
                        if _resolved_nn != net_name:
                            raise RuntimeError(
                                f"board.FindNet({net_name!r}) returned mismatched net {_resolved_nn!r}; "
                                f"aborting apply without mutating board"
                            )
                    if hasattr(net_item, 'GetNetCode'):
                        _want_z_net_id = int(net_item.GetNetCode())
                    _r_sn = zone.SetNet(net_item)
                    if _r_sn is False:
                        raise RuntimeError("ZONE.SetNet returned False; aborting apply without mutating board")
                    if hasattr(zone, 'GetNet'):
                        _gn = zone.GetNet()
                        if _gn is None:
                            raise RuntimeError(f"Prepared zone GetNet() returned None for {net_name!r}")
                        if hasattr(_gn, 'GetNetname'):
                            _got_znn = str(_gn.GetNetname() or '')
                            if _got_znn != net_name:
                                raise RuntimeError(
                                    f"Prepared zone net name mismatch: got {_got_znn!r}, want {net_name!r}; "
                                    f"aborting apply without mutating board"
                                )
                else:
                    _raw_nid = zone_data.get('net_id', 0)
                    if isinstance(_raw_nid, bool) or not isinstance(_raw_nid, int) or _raw_nid < 0:
                        raise RuntimeError(f"Invalid unnamed zone net_id {_raw_nid!r}; aborting apply without mutating board")
                    _want_z_net_id = _raw_nid
                    if zone.SetNetCode(_want_z_net_id) is False:
                        raise RuntimeError("ZONE.SetNetCode returned False; aborting apply without mutating board")
                if _want_z_net_id is not None and hasattr(zone, 'GetNetCode'):
                    _got_znc = int(zone.GetNetCode())
                    if _got_znc != int(_want_z_net_id):
                        raise RuntimeError(
                            f"Prepared zone net mismatch: got {_got_znc}, want {_want_z_net_id}; "
                            f"aborting apply without mutating board"
                        )
                if zone.SetLayer(_z_lid) is False:
                    raise RuntimeError("ZONE.SetLayer returned False; aborting apply without mutating board")
                if hasattr(zone, 'GetLayer'):
                    _got_zl = int(zone.GetLayer())
                    if _got_zl != int(_z_lid):
                        raise RuntimeError(
                            f"Prepared zone layer mismatch: got {_got_zl}, want {_z_lid}; "
                            f"aborting apply without mutating board"
                        )
                _populate_and_verify_outline(zone, _z_pts, _z_canon, f"Zone for '{key[0]}' on {key[1]}")
                # Codex P84-M7: verify ALL required pour property setters & available readbacks!
                _zprio = int(zone_data.get('priority', 0) or 0)
                if _zprio:
                    _setter = (getattr(zone, 'SetAssignedPriority', None)
                               or getattr(zone, 'SetPriority', None))
                    if _setter is None:
                        raise RuntimeError(f"Zone for '{key[0]}' on {key[1]} lacks priority setter for priority={_zprio}")
                    if _setter(_zprio) is False:
                        raise RuntimeError(f"Zone priority setter returned False for '{key[0]}' on {key[1]}")
                    _pgetter = (getattr(zone, 'GetAssignedPriority', None)
                                or getattr(zone, 'GetPriority', None))
                    if _pgetter is not None and int(_pgetter()) != _zprio:
                        raise RuntimeError(f"Zone priority readback mismatch: got {_pgetter()!r}, want {_zprio}")
                _z_cl_iu = int(mm_to_iu(zone_data.get('clearance', 0.2)))
                if zone.SetLocalClearance(_z_cl_iu) is False:
                    raise RuntimeError(f"ZONE.SetLocalClearance({_z_cl_iu}) returned False for '{key[0]}' on {key[1]}")
                if hasattr(zone, 'GetLocalClearance') and int(zone.GetLocalClearance()) != _z_cl_iu:
                    raise RuntimeError(f"ZONE.GetLocalClearance mismatch: got {zone.GetLocalClearance()!r}, want {_z_cl_iu}")
                _z_mt_iu = int(mm_to_iu(zone_data.get('min_thickness', 0.1)))
                if zone.SetMinThickness(_z_mt_iu) is False:
                    raise RuntimeError(f"ZONE.SetMinThickness({_z_mt_iu}) returned False for '{key[0]}' on {key[1]}")
                if hasattr(zone, 'GetMinThickness') and int(zone.GetMinThickness()) != _z_mt_iu:
                    raise RuntimeError(f"ZONE.GetMinThickness mismatch: got {zone.GetMinThickness()!r}, want {_z_mt_iu}")
                _z_pc_want = (
                    pcbnew.ZONE_CONNECTION_THERMAL
                    if zone_data.get('thermal_relief')
                    else pcbnew.ZONE_CONNECTION_FULL
                )
                if zone.SetPadConnection(_z_pc_want) is False:
                    raise RuntimeError(f"ZONE.SetPadConnection returned False for '{key[0]}' on {key[1]}")
                if hasattr(zone, 'GetPadConnection') and zone.GetPadConnection() != _z_pc_want:
                    raise RuntimeError(f"ZONE.GetPadConnection mismatch: got {zone.GetPadConnection()!r}, want {_z_pc_want!r}")
                _z_tr_iu = int(mm_to_iu(0.2))
                if zone_data.get('thermal_relief'):
                    if hasattr(zone, 'SetThermalReliefGap'):
                        if zone.SetThermalReliefGap(_z_tr_iu) is False:
                            raise RuntimeError(f"ZONE.SetThermalReliefGap returned False for '{key[0]}' on {key[1]}")
                        if hasattr(zone, 'GetThermalReliefGap') and int(zone.GetThermalReliefGap()) != _z_tr_iu:
                            raise RuntimeError("ZONE.GetThermalReliefGap readback mismatch")
                    if hasattr(zone, 'SetThermalReliefSpokeWidth'):
                        if zone.SetThermalReliefSpokeWidth(_z_tr_iu) is False:
                            raise RuntimeError(f"ZONE.SetThermalReliefSpokeWidth returned False for '{key[0]}' on {key[1]}")
                        if hasattr(zone, 'GetThermalReliefSpokeWidth') and int(zone.GetThermalReliefSpokeWidth()) != _z_tr_iu:
                            raise RuntimeError("ZONE.GetThermalReliefSpokeWidth readback mismatch")
                else:
                    try:
                        zone.SetThermalReliefGap(_z_tr_iu)
                        zone.SetThermalReliefSpokeWidth(_z_tr_iu)
                    except Exception:
                        pass
                try:
                    zone.HatchBorder()
                except Exception:
                    pass
                _repl_keys_cnt = _TxCounter(_tx_zone_key(_rz) for _rz in _z_replaces)
                _zk_new = _tx_zone_key(zone)
                if not _tx_uuid(zone) and (_pre_tx_zone_multiset[_zk_new] - _repl_keys_cnt[_zk_new]) > 0:
                    raise RuntimeError(
                        f"Zone for '{key[0]}' on {key[1]} has empty KIID colliding with an existing zone; "
                        f"refusing ambiguous transaction without mutating board"
                    )
                if _z_replaces:
                    _zones_to_remove.extend(_z_replaces)
                _prepared_pour_zones.append((zone, key, bool(_z_replaces)))

        def _checked_remove(_it):
            _cnt_before = len(list(board.GetTracks()))
            _res_rm = board.RemoveNative(_it)
            if _res_rm is False:
                raise RuntimeError("board.RemoveNative returned False")
            if len(list(board.GetTracks())) != _cnt_before - 1:
                raise RuntimeError("board.RemoveNative did not remove item from live board")

        def _checked_add(_it):
            _cnt_before = len(list(board.GetTracks()))
            _res_ad = board.Add(_it)
            if _res_ad is False:
                raise RuntimeError("board.Add returned False")
            if len(list(board.GetTracks())) != _cnt_before + 1:
                raise RuntimeError("board.Add did not insert item onto live board")

        _valid_cu_set = set(
            getattr(getattr(self, 'pcb_data', None), 'board_info', None).copper_layers or ()
        ) if getattr(getattr(self, 'pcb_data', None), 'board_info', None) else None
        if not _valid_cu_set:
            _valid_cu_set = set(name_to_id.keys()) if name_to_id else None

        _attempted_removes = []
        _confirmed_removes = _TxCounter()
        _attempted_adds = []
        _attempted_zone_removes = []
        _confirmed_zone_removes = _TxCounter()
        _attempted_zone_adds = []
        _swap_journal = {}
        vias_added = 0
        tracks_added = 0
        zones_added = 0
        new_zone_objs = []
        try:
            from .gui_utils import move_copper_graphics_to_silkscreen_board
            gfx_moved = move_copper_graphics_to_silkscreen_board(board)
            if gfx_moved:
                print(f"Moved {gfx_moved} copper graphic(s)/logo(s) to silkscreen")

            if _matched_strip_items:
                for item in _matched_strip_items:
                    _rk = _tx_item_key(item)
                    _attempted_removes.append((item, _rk))
                    _checked_remove(item)
                    _confirmed_removes[_rk] += 1
                print(f"Removed {len(_matched_strip_items)} cleanup-stripped segment(s)/via(s)")

            if _ripped_items:
                for item in _ripped_items:
                    _rk = _tx_item_key(item)
                    _attempted_removes.append((item, _rk))
                    _checked_remove(item)
                    _confirmed_removes[_rk] += 1
                print(f"Removed {len(_ripped_items)} old track/via(s) of {len(ripped)} ripped net(s)")

            _swaps = getattr(self, '_reconnect_swap_data', None) or {}
            # Codex P80-H1: dispatch ALL FOUR swap channels (including target_swap_info)!
            if any(_swaps.get(k) for k in ('target_swap_info',
                                           'single_ended_target_swap_info',
                                           'all_segment_modifications',
                                           'pad_swaps')):
                # Codex P79-H2 & P80-H1/H2: journal swaps strictly and let failures roll back tx!
                from .board_swaps import apply_swaps_to_board
                apply_swaps_to_board(
                    board, _swaps, journal=_swap_journal, strict=True,
                    valid_copper_layers=_valid_cu_set,
                )
                print("Applied reconnect swap/modification channel(s) "
                      "to the live board (#484)")

            for via in _prepared_vias:
                _attempted_adds.append((via, _tx_item_key(via)))
                _checked_add(via)
                vias_added += 1
            for track in _prepared_tracks:
                _attempted_adds.append((track, _tx_item_key(track)))
                _checked_add(track)
                tracks_added += 1

            # Codex P81-H4 & P82-H1: apply zone removals & additions inside the SAME transaction!
            for _old_z in _zones_to_remove:
                _zk = _tx_zone_key(_old_z)
                _attempted_zone_removes.append((_old_z, _zk))
                _z_cnt_b = len(list(board.Zones())) if hasattr(board, 'Zones') else None
                _r_zrm = board.RemoveNative(_old_z)
                if _r_zrm is False or (_z_cnt_b is not None and len(list(board.Zones())) != _z_cnt_b - 1):
                    raise RuntimeError("board.RemoveNative failed for replaced zone")
                _confirmed_zone_removes[_zk] += 1
                zones_replaced += 1
            for _kz in _prepared_keepout_zones:
                _zk = _tx_zone_key(_kz)
                _attempted_zone_adds.append((_kz, _zk))
                _z_cnt_b = len(list(board.Zones())) if hasattr(board, 'Zones') else None
                _r_zad = board.Add(_kz)
                if _r_zad is False or (_z_cnt_b is not None and len(list(board.Zones())) != _z_cnt_b + 1):
                    raise RuntimeError("board.Add failed for keepout zone")
                zones_added += 1
            for _pz, _zkey, _was_rep in _prepared_pour_zones:
                if _was_rep:
                    print(f"Replacing existing zone for '{_zkey[0]}' on {_zkey[1]}")
                _zk = _tx_zone_key(_pz)
                _attempted_zone_adds.append((_pz, _zk))
                _z_cnt_b = len(list(board.Zones())) if hasattr(board, 'Zones') else None
                _r_zad = board.Add(_pz)
                if _r_zad is False or (_z_cnt_b is not None and len(list(board.Zones())) != _z_cnt_b + 1):
                    raise RuntimeError("board.Add failed for copper pour zone")
                new_zone_objs.append(_pz)
                zones_added += 1
        except Exception as _tx_err:
            _rb_errors = []
            # 0. Roll back zone additions & removals using stable `_tx_zone_key` multisets
            #    with full exception isolation so a zone error NEVER interrupts copper rollback (Codex P82-H1)!
            if _attempted_zone_adds or _attempted_zone_removes:
                _live_zones_now = None
                if hasattr(board, 'Zones'):
                    try:
                        _live_zones_now = list(board.Zones())
                    except Exception as _zge:
                        _rb_errors.append(f"Zones() failed during rollback: {_zge}")
                _surviving_z_exp = _pre_tx_zone_multiset - _confirmed_zone_removes
                if _live_zones_now is not None:
                    _live_z_by_key = {}
                    for _lz in _live_zones_now:
                        _live_z_by_key.setdefault(_tx_zone_key(_lz), []).append(_lz)
                    for _za, _zak in reversed(_attempted_zone_adds):
                        _zcands = _live_z_by_key.get(_zak)
                        if _zcands and len(_zcands) > _surviving_z_exp[_zak]:
                            _z_rm_target = next((_c for _c in _zcands if _c is _za), _zcands[0])
                            _zcands.remove(_z_rm_target)
                            try:
                                _r_zrm = board.RemoveNative(_z_rm_target)
                                if _r_zrm is False:
                                    _rb_errors.append("RemoveNative added zone returned False")
                            except Exception as _re_za:
                                _rb_errors.append(f"RemoveNative added zone failed: {_re_za}")
                else:
                    for _za, _zak in reversed(_attempted_zone_adds):
                        try:
                            _r_zrm = board.RemoveNative(_za)
                            if _r_zrm is False:
                                _rb_errors.append("RemoveNative added zone returned False")
                        except Exception as _re_za:
                            _rb_errors.append(f"RemoveNative added zone failed: {_re_za}")
                _cur_z_multiset = None
                if hasattr(board, 'Zones'):
                    try:
                        _cur_z_multiset = _TxCounter(_tx_zone_key(_z) for _z in list(board.Zones()))
                    except Exception as _zge2:
                        _rb_errors.append(f"Zones() failed before restore: {_zge2}")
                for _zr, _zrk in reversed(_attempted_zone_removes):
                    if _cur_z_multiset is None or _cur_z_multiset[_zrk] < _pre_tx_zone_multiset[_zrk]:
                        try:
                            _r_zad = board.Add(_zr)
                            if _r_zad is False:
                                _rb_errors.append("Re-add removed zone returned False")
                            elif _cur_z_multiset is not None:
                                _cur_z_multiset[_zrk] += 1
                        except Exception as _re_zr:
                            _rb_errors.append(f"Re-add removed zone failed: {_re_zr}")
                if hasattr(board, 'Zones'):
                    try:
                        _post_z_multiset = _TxCounter(_tx_zone_key(_z) for _z in list(board.Zones()))
                        if _post_z_multiset != _pre_tx_zone_multiset:
                            _rb_errors.append("post-rollback board zone multiset diverged from pre-transaction snapshot")
                    except Exception as _ze_v:
                        _rb_errors.append(f"post-rollback zone verification failed: {_ze_v}")
            # 1. Undo swap layer/net mutations (including pads & stubs) in reverse order first,
            #    verifying BOTH return value and post-call getter (Codex P80-H1)!
            for _sw_item, _old_l in reversed(_swap_journal.get('layer_changes') or ()):
                try:
                    _r_sl = _sw_item.SetLayer(_old_l)
                    if _r_sl is False or _sw_item.GetLayer() != _old_l:
                        _rb_errors.append(f"Restore swap track layer failed (ret={_r_sl!r}, actual={_sw_item.GetLayer()!r}, want={_old_l!r})")
                except Exception as _re_sl:
                    _rb_errors.append(f"Restore swap track layer failed: {_re_sl}")
            for _sw_item, _old_n in reversed(_swap_journal.get('net_changes') or ()):
                try:
                    _r_sn = _sw_item.SetNetCode(_old_n)
                    if _r_sn is False or _sw_item.GetNetCode() != _old_n:
                        _rb_errors.append(f"Restore swap item net failed (ret={_r_sn!r}, actual={_sw_item.GetNetCode()!r}, want={_old_n!r})")
                except Exception as _re_sn:
                    _rb_errors.append(f"Restore swap item net failed: {_re_sn}")
            # 2. Remove added items (both prepared copper AND swap-added tracks) by full stable
            #    identity (including protection attrs), only removing copies in excess of expected
            #    surviving pre-tx items so a pre-insert `board.Add` failure can never remove an
            #    untouched pre-existing item with same key!
            _all_added_pairs = list(_attempted_adds) + [
                (_st, _tx_item_key(_st)) for _st in (_swap_journal.get('added_tracks') or ())
            ]
            _surviving_expected = _pre_tx_multiset - _confirmed_removes
            try:
                _live_now = list(board.GetTracks())
            except Exception as _ge:
                _live_now = None
                _rb_errors.append(f"GetTracks failed during rollback: {_ge}")
            if _live_now is not None:
                _live_by_key = {}
                for _lt in _live_now:
                    _live_by_key.setdefault(_tx_item_key(_lt), []).append(_lt)
                for _ai, _ak in reversed(_all_added_pairs):
                    _cands = _live_by_key.get(_ak)
                    if _cands and len(_cands) > _surviving_expected[_ak]:
                        _target_rm = next((_c for _c in _cands if _c is _ai), _cands[0])
                        _cands.remove(_target_rm)
                        try:
                            _r_rma = board.RemoveNative(_target_rm)
                            if _r_rma is False:
                                _rb_errors.append("RemoveNative added item returned False")
                        except Exception as _re_a:
                            _rb_errors.append(f"RemoveNative added item failed: {_re_a}")
            else:
                for _ai, _ak in reversed(_all_added_pairs):
                    try:
                        _r_rma = board.RemoveNative(_ai)
                        if _r_rma is False:
                            _rb_errors.append("RemoveNative added item returned False")
                    except Exception as _re_a:
                        _rb_errors.append(f"RemoveNative added item failed: {_re_a}")
            # 3. Restore removed tracks/vias that are still absent (by stable multiset deficit)!
            try:
                _cur_multiset = _TxCounter(_tx_item_key(_t) for _t in list(board.GetTracks()))
            except Exception as _ge2:
                _cur_multiset = None
                _rb_errors.append(f"GetTracks failed before restore: {_ge2}")
            for _ri, _rk in reversed(_attempted_removes):
                if _cur_multiset is None or _cur_multiset[_rk] < _pre_tx_multiset[_rk]:
                    try:
                        _r_add = board.Add(_ri)
                        if _r_add is False:
                            _rb_errors.append("Re-add removed item returned False")
                        elif _cur_multiset is not None:
                            _cur_multiset[_rk] += 1
                    except Exception as _re_r:
                        _rb_errors.append(f"Re-add removed item failed: {_re_r}")
            # 4. Restore board + footprint graphic layers and verify restoration!
            for _drw, _orig_l in _gfx_orig_layers:
                try:
                    if _drw.GetLayer() != _orig_l:
                        _r_gl = _drw.SetLayer(_orig_l)
                        if _r_gl is False or _drw.GetLayer() != _orig_l:
                            _rb_errors.append(f"Restore graphic layer failed (want={_orig_l!r}, actual={_drw.GetLayer()!r})")
                except Exception as _re_g:
                    _rb_errors.append(f"Restore graphic layer failed: {_re_g}")
            # 5. Final post-rollback multiset verification against pre-tx snapshot (Codex P79-H3, P80-H3)!
            try:
                _post_rb_multiset = _TxCounter(_tx_item_key(_t) for _t in list(board.GetTracks()))
                if _post_rb_multiset != _pre_tx_multiset:
                    _rb_errors.append("post-rollback board copper multiset diverged from pre-transaction snapshot")
            except Exception as _ge3:
                _rb_errors.append(f"post-rollback verification failed: {_ge3}")
            if _rb_errors:
                raise RuntimeError(
                    f"GUI board apply failed ({_tx_err}) and rollback was incomplete "
                    f"({'; '.join(_rb_errors)}); manual board reload required"
                ) from _tx_err
            raise

        # One-shot state cleared ONLY after full copper + zone transaction commit (Codex P78-H6, P81-H4)!
        self._strip_segments = []
        self._reconnect_swap_data = {}
        if hasattr(self, '_new_vias'):
            self._new_vias = []
        if hasattr(self, '_new_segments'):
            self._new_segments = []
        if hasattr(self, '_new_zones'):
            self._new_zones = []

        if vias_added > 0 or tracks_added > 0 or zones_added > 0:
            print(f"Added to board: {zones_added} zones, {vias_added} vias, {tracks_added} tracks")

        # Hand the zone tally to the completion message. The pour itself is the
        # product here -- vias/traces are structurally 0 since the plane step
        # stopped placing taps (#492/#562), so a dialog reporting only those two
        # reads as "nothing happened" on a perfectly successful pour, and hides
        # the one number that explains a no-op: zones SKIPPED because the net
        # already has a zone on that layer (the "Skip existing zones" box).
        # Replacements are reported apart: they are pours that DID change.
        self._last_zone_counts = (zones_added, zones_skipped)
        self._last_zones_replaced = zones_replaced

        # NO bare BuildConnectivity here: the taps/stitch vias just added sit
        # under the EXISTING (stale) fills, and building connectivity before
        # the refill flips their netcodes to the zones' nets (see
        # refill_all_zones's docstring). The refill below rebuilds
        # connectivity itself, after the fills have correct knockouts.

        # Teardrops, if the shared "Add teardrops" checkbox is on (#489 §9). Both
        # plane modes apply copper into pcbnew, so the writers' file-side pass
        # never runs here -- and config['add_teardrops'] was read by the create
        # path but never supplied, so the checkbox did nothing on this tab.
        _tdcfg = getattr(self, "_plane_drc_config", None) or {}
        if _tdcfg.get('add_teardrops'):
            from .gui_utils import apply_teardrops_to_board
            apply_teardrops_to_board(board)

        # Fill any newly-added zones so they appear as solid copper without
        # the user needing to run "Fill All Zones" (B) manually.
        # Re-fill EVERY zone (not just newly-created ones): a repair step adds
        # tap/reconnect copper into EXISTING plane zones, which must pull back
        # around it, and later signal steps add copper these planes must clear
        # too (#362). Filling only new_zone_objs left the existing planes stale.
        from .gui_utils import refill_all_zones
        self._apply_status("Refilling zones (KiCad exact fill)...")
        _rf = refill_all_zones(board)
        if _rf:
            print(f"Filled/refilled {_rf} zone(s)")
        elif new_zone_objs:
            print(f"Warning: could not auto-fill zones. Press B in pcbnew to fill manually.")

        # Plane-copper cleanup -- CLI/GUI PARITY. The CLI plane mains run
        # clean_plane_copper on their OUTPUT FILE after every plane step
        # (dead-end trim, stub-gap snap, graze prune); the GUI must do the same
        # or it ships plane copper the CLI strips (rp2350: ~18 redundant GND
        # segments at create alone). Runs unconditionally now: the delta is
        # computed from build_pcb_data_from_board(board) -- the SAME source as
        # the live board and validated at parser parity -- so the removal-match
        # is reliable (the earlier KICAD_GUI_PLANE_CLEANUP gate guarded against a
        # coord mismatch that no longer applies). _run_plane_copper_cleanup is
        # best-effort (try/except) and BuildConnectivity-gated, so a bad match
        # can never break an already-applied plane result.
        self._run_plane_copper_cleanup(board, get_layer_id)

        # Castellated landings (run-6 fix 1.7, GUI twin of the plane mains'
        # retract_castellated_landings): plane taps/joins that landed inside a
        # castellated pad's edge-clearance zone are pulled to its inner reach.
        from .gui_utils import apply_castellated_landing_retract
        try:
            _live_edge = (board.GetDesignSettings().m_CopperEdgeClearance
                          or 0) / 1e6
        except Exception:
            _live_edge = 0.0
        _cfg_edge = (getattr(self, '_plane_drc_config', {}) or {}).get(
            'board_edge_clearance') or 0.0
        apply_castellated_landing_retract(board, max(_cfg_edge, _live_edge))

        # Make the live board's DRC constraints consistent with the plane routing
        # floors (issue #160), mirroring route_planes.py's auto-fix. Best-effort.
        cfg = getattr(self, "_plane_drc_config", None)
        if cfg and cfg.get('fix_drc_settings', True):
            try:
                from fix_kicad_drc_settings import (compute_targets, severity_plan,
                                                    apply_targets_to_board, fab_edge_floor)
                # Grade at the smallest clearance any step actually routed at
                # (e.g. fine-pitch taps below nominal), mirroring the CLI.
                import clearance_ledger
                eff_clearance = clearance_ledger.effective(cfg.get('clearance')) \
                    if cfg.get('clearance') else cfg.get('clearance')
                targets = compute_targets(
                    clearance=eff_clearance,
                    hole_to_hole=cfg.get('hole_to_hole_clearance'),
                    edge_clearance=cfg.get('board_edge_clearance'),
                    track_width=cfg.get('track_width'),
                    via_diameter=cfg.get('via_size'),
                    via_drill=cfg.get('via_drill'),
                    fab_edge=fab_edge_floor(),
                    # #530: caps min_clearance at the smallest pad override
                    minima=board_minima_from_live(board))
                # #856: severities only on explicit request; {} = untouched.
                _sev = severity_plan() if cfg.get('relax_drc_severities') else {}
                if apply_targets_to_board(
                        board, targets, _sev,
                        clamp_nondefault_netclasses=cfg.get('clamp_netclasses', False)):
                    board.SetModified()
                    print("DRC settings: loosened Board Setup floors to the plane routing values")
            except Exception as e:
                print(f"(skipped DRC-settings write-back: {e})")

        self._apply_status("Refreshing the board view...")
        pcbnew.Refresh()

        # Sync pcb_data
        self._apply_status("Syncing board data...")
        if self.sync_pcb_data_callback:
            self.sync_pcb_data_callback()

        # #693: gated on the shared "Fix DRC settings after routing"
        # checkbox, like the netclass/severity writeback above -- it used to
        # run unconditionally, so an unchecked box still moved the board's
        # Board Setup floors. The CLI gates its twin on
        # --no-fix-drc-settings.
        _cfg = getattr(self, '_plane_drc_config', {}) or {}
        if _cfg.get('fix_drc_settings', True):
            from .gui_utils import update_live_drc_floors
            update_live_drc_floors(
                board,
                clearance=_cfg.get('clearance'),
                track_width=_cfg.get('track_width'),
                via_size=_cfg.get('via_size'),
                via_drill=_cfg.get('via_drill'),
                hole_to_hole=_cfg.get('hole_to_hole_clearance'),
                # #581: recorded as route_planes.py records it
                same_net_pad_clearance=_cfg.get('same_net_pad_clearance'))

        # (No oracle recheck here, #562: after plane CREATION the remaining
        # gaps are deliberate -- the route step's in-run plane finalize and
        # its post-apply staged-save oracle (swig_gui, shared core
        # gui_utils.run_kicad_oracle_on_live_board) own plane completion.
        # Stitching gaps at pour time is premature copper.)

        # LAST -- final refill so the pour reflects every via/track above.
        from .gui_utils import refill_all_zones
        refill_all_zones(board)

    def _run_plane_copper_cleanup(self, board, get_layer_id):
        """CLI/GUI parity: apply the shared plane-copper cleanup delta
        (pcb_modification.compute_plane_copper_cleanup -- the SAME core the CLI
        clean_plane_copper file front runs) to the LIVE board. Best-effort; a
        failure here never blocks the plane result already applied."""
        names = getattr(self, '_plane_net_names', None)
        if not names:
            return
        try:
            import pcbnew
            import routing_defaults as defaults
            from kicad_parser import build_pcb_data_from_board
            from pcb_modification import compute_plane_copper_cleanup
            cfg = getattr(self, '_plane_drc_config', {}) or {}
            clearance = cfg.get('clearance') or defaults.CLEARANCE
            grid_step = cfg.get('grid_step', defaults.GRID_STEP)
            self._apply_status("Plane cleanup: reading the live board...")
            pcb = build_pcb_data_from_board(board)
            # Runs on the UI thread, so it reports through _apply_status (which
            # forces the repaint) rather than the engine-thread callback. This
            # is the shared 13-pass pipeline -- it named none of its passes.
            track_width = cfg.get('track_width') or defaults.TRACK_WIDTH
            delta = compute_plane_copper_cleanup(
                pcb, names, clearance, grid_step,
                progress_callback=(lambda c, t, m:
                                   self._apply_status(f"{m} ({c}/{t})" if t else m)),
                track_width=track_width)
            if delta.is_empty:
                return

            # Remove stripped segments/vias: match live board items by rounded
            # endpoint(s)+net, same key style as the ripped-copper strip loop.
            from collections import Counter as _GuiRmCounter
            rm_uuids = set()
            rm_counts = _GuiRmCounter()
            for s in delta.segments_to_remove:
                _su = getattr(s, 'uuid', None)
                if _su:
                    rm_uuids.add(str(_su))
                _pa = (round(float(s.start_x), 6), round(float(s.start_y), 6))
                _pb = (round(float(s.end_x), 6), round(float(s.end_y), 6))
                _lo, _hi = (_pa, _pb) if _pa <= _pb else (_pb, _pa)
                _lid = get_layer_id(str(s.layer))
                rm_counts[(_lo, _hi, s.net_id, _lid, round(float(s.width), 4))] += 1
            via_keys = set()
            for v in delta.vias_to_remove:
                via_keys.add((round(v.x, 3), round(v.y, 3), v.net_id))
            _arc_t = getattr(pcbnew, 'PCB_ARC_T', None)
            removed = 0
            for item in list(board.GetTracks()):
                if hasattr(item, 'IsLocked') and item.IsLocked():
                    continue
                if item.Type() == pcbnew.PCB_VIA_T:
                    k = (round(pcbnew.ToMM(item.GetPosition().x), 3),
                         round(pcbnew.ToMM(item.GetPosition().y), 3),
                         item.GetNetCode())
                    if k in via_keys:
                        board.RemoveNative(item)
                        removed += 1
                    continue
                if _arc_t is not None and item.Type() == _arc_t:
                    continue
                _iu = None
                try:
                    if hasattr(item, 'm_Uuid') and hasattr(item.m_Uuid, 'AsString'):
                        _iu = str(item.m_Uuid.AsString())
                except Exception:
                    _iu = None
                _pa = (round(pcbnew.ToMM(item.GetStart().x), 6),
                       round(pcbnew.ToMM(item.GetStart().y), 6))
                _pb = (round(pcbnew.ToMM(item.GetEnd().x), 6),
                       round(pcbnew.ToMM(item.GetEnd().y), 6))
                _lo, _hi = (_pa, _pb) if _pa <= _pb else (_pb, _pa)
                _kw = (_lo, _hi, item.GetNetCode(), item.GetLayer(), round(pcbnew.ToMM(item.GetWidth()), 4))
                if _iu and _iu in rm_uuids:
                    board.RemoveNative(item)
                    rm_uuids.discard(_iu)
                    if rm_counts.get(_kw, 0) > 0:
                        rm_counts[_kw] -= 1
                    removed += 1
                elif rm_counts.get(_kw, 0) > 0:
                    board.RemoveNative(item)
                    rm_counts[_kw] -= 1
                    removed += 1

            # Add connector/replacement segments (snap connectors, micro-shift
            # replacements, soft-joint bridges).
            added = 0
            for s in delta.connectors:
                track = pcbnew.PCB_TRACK(board)
                track.SetStart(pcbnew.VECTOR2I(mm_to_iu(s.start_x),
                                               mm_to_iu(s.start_y)))
                track.SetEnd(pcbnew.VECTOR2I(mm_to_iu(s.end_x),
                                             mm_to_iu(s.end_y)))
                track.SetWidth(mm_to_iu(s.width))
                track.SetLayer(get_layer_id(s.layer))
                track.SetNetCode(s.net_id)
                board.Add(track)
                added += 1

            if removed or added or delta.snapped:
                # refill-first (rebuilds connectivity itself): a bare
                # BuildConnectivity over stale fills flips new copper's nets.
                from .gui_utils import refill_all_zones
                refill_all_zones(board)
                print(f"Plane cleanup: closed {delta.snapped} stub gap(s), "
                      f"trimmed {len(delta.segments_to_remove)} dead-end "
                      f"segment(s), added {added} connector(s)")
        except Exception as e:
            print(f"Warning: plane copper cleanup skipped ({e})")

    def get_assignments(self):
        """Get list of net→layer assignments."""
        return self.assignment_panel.get_assignments()
