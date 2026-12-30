"""Memory debugging utilities for tracking routing memory usage."""
from __future__ import annotations

import sys
from typing import Dict, Any, Optional

# Try to import memory tracking libraries (graceful fallback)
_HAS_RESOURCE = False
_HAS_PSUTIL = False

try:
    import resource
    _HAS_RESOURCE = True
except ImportError:
    pass

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    pass


def get_process_memory_mb() -> float:
    """Get current process memory usage in MB.

    Tries multiple methods in order of reliability:
    1. psutil (most accurate, cross-platform)
    2. resource (Unix only)
    """
    if _HAS_PSUTIL:
        process = psutil.Process()
        return process.memory_info().rss / (1024 * 1024)

    if _HAS_RESOURCE:
        # maxrss is in KB on Linux, bytes on macOS
        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == 'darwin':
            return maxrss / (1024 * 1024)  # bytes to MB
        return maxrss / 1024  # KB to MB

    return 0.0  # Unable to measure


def format_memory_stats(label: str, memory_mb: float, delta_mb: Optional[float] = None) -> str:
    """Format memory statistics for display."""
    if delta_mb is not None and abs(delta_mb) > 0.1:
        sign = "+" if delta_mb > 0 else ""
        return f"[MEMORY] {label}: {memory_mb:.1f} MB ({sign}{delta_mb:.1f} MB)"
    return f"[MEMORY] {label}: {memory_mb:.1f} MB"


def estimate_net_obstacles_cache_mb(cache: Dict) -> float:
    """Estimate memory size of net_obstacles_cache (Dict[int, NetObstacleData])."""
    if not cache:
        return 0.0

    total = sys.getsizeof(cache)
    for net_id, data in cache.items():
        total += sys.getsizeof(net_id)
        total += sys.getsizeof(data)
        if hasattr(data, 'blocked_cells'):
            # numpy arrays: use nbytes for actual memory usage
            if hasattr(data.blocked_cells, 'nbytes'):
                total += data.blocked_cells.nbytes
            else:
                total += sys.getsizeof(data.blocked_cells)
                total += len(data.blocked_cells) * 24  # tuple of 3 ints (legacy)
        if hasattr(data, 'blocked_vias'):
            if hasattr(data.blocked_vias, 'nbytes'):
                total += data.blocked_vias.nbytes
            else:
                total += sys.getsizeof(data.blocked_vias)
                total += len(data.blocked_vias) * 16  # tuple of 2 ints (legacy)
        # #815: segment keep-outs live in the SPAN arrays, so a report that
        # counts only the cell arrays now under-reports the cache badly.
        for _attr in ('blocked_cell_spans', 'blocked_via_spans', 'blocked_vias_small'):
            _a = getattr(data, _attr, None)
            if _a is not None and hasattr(_a, 'nbytes'):
                total += _a.nbytes
    return total / (1024 * 1024)


def estimate_track_proximity_cache_mb(cache: Dict) -> float:
    """Estimate memory size of track_proximity_cache (numpy arrays)."""
    if not cache:
        return 0.0

    total = sys.getsizeof(cache)
    for net_id, arr in cache.items():
        total += sys.getsizeof(net_id)
        if hasattr(arr, 'nbytes'):
            # numpy array: 4 columns * 4 bytes (int32) = 16 bytes per row
            total += arr.nbytes + 128  # array overhead
        else:
            # Fallback for old dict format
            total += sys.getsizeof(arr)
    return total / (1024 * 1024)


def estimate_routed_paths_mb(paths: Dict) -> float:
    """Estimate memory size of routed_net_paths (Dict[int, List[Tuple]])."""
    if not paths:
        return 0.0

    total = sys.getsizeof(paths)
    for net_id, path in paths.items():
        total += sys.getsizeof(net_id) + sys.getsizeof(path)
        if path:
            total += len(path) * 24  # tuple of 3 ints per coordinate
    return total / (1024 * 1024)


def format_obstacle_map_stats(obstacles) -> str:
    """Format Rust GridObstacleMap statistics."""
    if obstacles is None or not hasattr(obstacles, 'get_stats'):
        return "[MEMORY] Obstacle map: N/A (no get_stats method)"

    stats = obstacles.get_stats()
    # get_stats() returns 7 counts (free_vias was added later); tolerate 6 or 7.
    blocked_cells, blocked_vias, stub_prox, layer_prox, cross_layer, source_target = stats[:6]
    free_vias = stats[6] if len(stats) > 6 else 0

    # hashbrown/FxHashMap effective bytes/entry (key+value+control, ~0.875 load):
    # (u64,u16)/(u64,i32) maps ~24B; FxHashSet<u64> ~16B. Round to ~24B for maps,
    # ~16B for the sets (allowed/source_target/free_vias are sets).
    MAP_B, SET_B = 24, 16
    map_entries = blocked_cells + blocked_vias + stub_prox + layer_prox + cross_layer
    set_entries = source_target + free_vias
    estimated_mb = (map_entries * MAP_B + set_entries * SET_B) / (1024 * 1024)

    return (f"[MEMORY] Rust obstacle map: ~{estimated_mb:.1f} MB estimated\n"
            f"         blocked_cells: {blocked_cells:,}, blocked_vias: {blocked_vias:,}\n"
            f"         stub_proximity: {stub_prox:,}, layer_proximity: {layer_prox:,}\n"
            f"         cross_layer: {cross_layer:,}, source_target: {source_target:,}, free_vias: {free_vias:,}")


# ---------------------------------------------------------------------------
# Phase-boundary memory release & allocator trimming (GitHub #42, #45)
# ---------------------------------------------------------------------------
_LIBC_MALLOC_TRIM = None

# Derived/ephemeral caches attached directly to PCBData instances.
# NEVER include functional board/run attributes (_copper_epoch, _pending_cap_moves,
# _pairwise_clearances, _net_keepouts, _plane_fill_net_clearances, _via_unblock_blame,
# _unblock_via_sizes, _via_unblock_failed, _net_tie_lift, _net_tie_price,
# _graphic_own_pad_lift, _graphic_own_pad_via_lift, _route_trace, _inflight_copper,
# _isolated_fill, _base, _via_rung_unsafe).
PCB_HEAVY_MAP_CACHE_KEYS = (
    '_tap_map_cache',
    '_tap_bi_elem_memo',
    '_rescue_map_cache',
    '_inc_rescue_templates',
    '_inc_rescue_seen_counts',
    '_si_net_pf_cache',
    '_si_bucket_pf_cache',
    '_si_union_pf_cache',
    '_si_last_full_union_pf',
    '_wt4_ref_static_voids_pf',
    '_wt4_ref_dyn_sig_pf_cache',
    '_wt4_ref_dyn_poured_pf_cache',
)

PCB_EPHEMERAL_CACHE_KEYS = (
    '_thermal_copper_spatial_index_cache',
    '_thermal_pads_spatial_cache',
    '_thermal_iso_base_cache',
    '_thermal_pad_spoke_index_cache',
    '_tap_map_cache',
    '_tap_bi_elem_memo',
    '_tap_spatial_index_cache',
    '_tap_art_index',
    '_rescue_map_cache',
    '_inc_rescue_templates',
    '_inc_rescue_seen_counts',
    '_thermal_spoke_guard_cache',
    '_edge_grid_cache',
    '_filled_graphic_shapes_cache',
    '_graphic_segs_cache',
    '_graphic_own_pad_nets_cache',
    '_rescue_pad_bound_cache',
    '_rescue_pad_grid_cache',
    '_edge_mask_cache',
    '_cutout_mask_cache',
    '_foreign_pad_arr_cache',
    '_foreign_seg_arr_cache',
    '_foreign_via_arr_cache',
    '_foreign_hole_cap_cache',
    '_pfm_copper_grid_cache',
    '_pfm_static_sig_cache',
    '_pfm_init_pk_cache',
    '_pob_pad_geom_cache',
    '_prc_pad_grid_cache',
    '_conn_pad_pack_cache',
    '_moat_domain_grids',
    '_nr_copper_buckets',
    '_oracle_ntc_cache',
    '_si_net_pf_cache',
    '_si_bucket_pf_cache',
    '_si_union_pf_cache',
    '_si_last_full_union_pf',
    '_si_own_pad_exempt_cache',
    '_wt4_ref_static_voids_pf',
    '_wt4_ref_dyn_sig_cache',
    '_wt4_ref_dyn_poured_cache',
    '_wt4_ref_dyn_sig_pf_cache',
    '_wt4_ref_dyn_poured_pf_cache',
    '_wt4_ref_dyn_sig_bcache',
    '_wt4_ref_dyn_poured_bcache',
    '_wt4_ref_seg_runs_cache',
    '_wt4_ref_seg_gruns_cache',
)


def _get_malloc_trim():
    global _LIBC_MALLOC_TRIM
    if _LIBC_MALLOC_TRIM is not None:
        return _LIBC_MALLOC_TRIM
    if not sys.platform.startswith('linux'):
        _LIBC_MALLOC_TRIM = False
        return False
    try:
        import ctypes
        fn = None
        for _lib_name in (None, 'libc.so.6'):
            try:
                libc = ctypes.CDLL(_lib_name)
                cand = getattr(libc, 'malloc_trim', None)
                if cand is not None:
                    fn = cand
                    break
            except OSError:
                continue
        if fn is None:
            _LIBC_MALLOC_TRIM = False
            return False
        fn.argtypes = [ctypes.c_size_t]
        fn.restype = ctypes.c_int
        _LIBC_MALLOC_TRIM = fn
        return fn
    except Exception:
        _LIBC_MALLOC_TRIM = False
        return False


def trim_process_memory(*, clear_rust_tls: bool = True) -> bool:
    """Flush Rust TLS arenas/pools + mimalloc, run Python GC, and ask glibc to
    return freed heap arenas to the OS on Linux."""
    import gc
    if clear_rust_tls:
        try:
            import grid_router as _gr_trim
            _fn = getattr(_gr_trim, 'clear_thread_local_caches', None)
            if _fn is not None:
                _fn()
        except Exception:
            pass
    gc.collect()
    # Run Rust TLS/mimalloc collect a second time after gc.collect() drops any
    # PyO3 GridObstacleMap / ProximityField objects freed during collection.
    if clear_rust_tls:
        try:
            import grid_router as _gr_trim2
            _fn2 = getattr(_gr_trim2, 'clear_thread_local_caches', None)
            if _fn2 is not None:
                _fn2()
        except Exception:
            pass
    _trim = _get_malloc_trim()
    if _trim:
        try:
            return bool(_trim(0))
        except Exception:
            return False
    return False


def release_ephemeral_caches(
    pcb_data=None,
    *,
    clear_templates: bool = True,
    clear_prox_caches: bool = True,
    clear_fill_models: bool = False,
    clear_fill_static_base: bool = False,
    clear_raster_caches: bool = False,
    clear_pob_caches: bool = False,
    clear_fmp_cache: bool = False,
    clear_pcb_caches: bool = True,
    clear_pcb_heavy_maps_only: bool = False,
    clear_rust_tls: bool = True,
    trim: bool = True,
) -> None:
    """Release derived caches across Python and Rust at phase/lap boundaries."""
    _pdict = getattr(pcb_data, '__dict__', None) if pcb_data is not None else None
    if isinstance(_pdict, dict):
        if clear_pcb_caches:
            for _ck in PCB_EPHEMERAL_CACHE_KEYS:
                _pdict.pop(_ck, None)
        elif clear_pcb_heavy_maps_only:
            for _ck in PCB_HEAVY_MAP_CACHE_KEYS:
                _pdict.pop(_ck, None)
        if clear_fill_models:
            _pdict.pop('_plane_fill_models', None)
    if clear_templates or clear_raster_caches:
        try:
            import obstacle_map as _om_rel
            _clear_om = getattr(_om_rel, 'clear_obstacle_map_caches', None)
            if _clear_om is not None:
                _clear_om(clear_templates=clear_templates, clear_pad_caches=clear_raster_caches)
            elif clear_templates:
                _om_rel._BASE_MAP_TEMPLATE_CACHE.clear()
                _om_rel._BASE_MAP_WINDOW_TEMPLATE_CACHE.clear()
        except Exception:
            pass
    if clear_prox_caches:
        try:
            import obstacle_costs as _oc_rel
            _oc_rel._MERGE_MEMO.clear()
            _oc_rel._SOURCE_PROX_CACHE.clear()
            _oc_rel._BASE_PROX_CACHE.clear()
            _oc_rel._LAST_BASE_BY_DICT.clear()
            _oc_rel._FRAG_PROX_CACHE.clear()
            if hasattr(_oc_rel, '_BUCKET_PROX_CACHE'):
                _oc_rel._BUCKET_PROX_CACHE.clear()
            if hasattr(_oc_rel, '_PAIR_PROX_CACHE'):
                _oc_rel._PAIR_PROX_CACHE.clear()
            if hasattr(_oc_rel, '_SEEN_BUCKET_SIGS'):
                _oc_rel._SEEN_BUCKET_SIGS.clear()
            _oc_rel._COMBINED_PROX_CACHE.clear()
        except Exception:
            pass
        try:
            import routing_context as _rc_rel
            _rc_rel._DERIVED_SOURCES.clear()
        except Exception:
            pass
    if clear_fill_models:
        try:
            import plane_fill_model as _pfm_rel
            _pfm_clear = getattr(_pfm_rel, 'clear_fill_model_caches', None)
            if _pfm_clear is not None:
                _pfm_clear(clear_static_base=clear_fill_static_base)
        except Exception:
            pass
    if clear_raster_caches:
        try:
            import routing_utils as _ru_rel
            _ru_clear = getattr(_ru_rel, 'clear_raster_caches', None)
            if _ru_clear is not None:
                _ru_clear()
        except Exception:
            pass
    if clear_pob_caches:
        try:
            import plane_obstacle_builder as _pob_rel
            _pob_clear = getattr(_pob_rel, 'clear_pob_caches', None)
            if _pob_clear is not None:
                _pob_clear()
        except Exception:
            pass
    if clear_fmp_cache:
        try:
            import kicad_parser as _kp_rel
            _kp_clear = getattr(_kp_rel, 'clear_fmp_cache', None)
            if _kp_clear is not None:
                _kp_clear()
        except Exception:
            pass
    if trim:
        trim_process_memory(clear_rust_tls=clear_rust_tls)
