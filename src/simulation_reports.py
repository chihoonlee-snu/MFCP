"""CSV/XLSX result handling and simulation plotting helpers."""


from __future__ import annotations

import csv
import concurrent.futures
import itertools
import math
import os
import queue
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

from simulation_config import (
    Method,
    display_value,
    grid_keys,
    method_label,
    r_mode,
)

def read_one_row_csv(path: Path) -> Dict[str, object]:
    with path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows written to {path}")
    return dict(rows[0])


def to_float(value: object) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def certified_covered(row: Dict[str, object]) -> Optional[bool]:
    true_value = to_float(row.get("true_functional"))
    lower = to_float(row.get("lower_bound"))
    upper = to_float(row.get("upper_bound"))
    if true_value is None or lower is None or upper is None:
        return None
    return lower <= true_value <= upper


def certified_length(row: Dict[str, object]) -> Optional[float]:
    lower = to_float(row.get("lower_bound"))
    upper = to_float(row.get("upper_bound"))
    if lower is None or upper is None:
        return None
    return upper - lower


def endpoint_interval_length(row: Dict[str, object], endpoint: str) -> Optional[float]:
    """Return the interval length for one solver endpoint convention."""
    suffix_by_endpoint = {
        "incumbent": "value",
        "midpoint": "midpoint",
        "objbound": "obj_bound",
    }
    try:
        suffix = suffix_by_endpoint[endpoint]
    except KeyError as exc:
        raise ValueError(f"unknown interval endpoint: {endpoint}") from exc
    lower = to_float(row.get(f"lower_{suffix}"))
    upper = to_float(row.get(f"upper_{suffix}"))
    if lower is None or upper is None:
        return None
    return upper - lower


def endpoint_abs_gap(row: Dict[str, object], endpoint: str) -> Optional[float]:
    value = to_float(row.get(f"{endpoint}_value"))
    bound = to_float(row.get(f"{endpoint}_bound"))
    if value is None or bound is None:
        return None
    return abs(value - bound)


def final_tolerance_gap(row: Dict[str, object]) -> Optional[float]:
    gaps = [g for g in (endpoint_abs_gap(row, "lower"), endpoint_abs_gap(row, "upper")) if g is not None]
    return max(gaps) if gaps else None


def two_line_method_label(label: str) -> str:
    text = str(label)
    if " (" in text:
        head, suffix = text.split(" (", 1)
        return f"{head}\n({suffix}"
    parts = text.split("-")
    if len(parts) <= 2:
        return text
    split_at = max(1, len(parts) // 2)
    return "-".join(parts[:split_at]) + "\n" + "-".join(parts[split_at:])


def xtick_labels_overlap(fig: object, ax: object, padding_px: float = 2.0) -> bool:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bboxes = []
    for tick in ax.xaxis.get_major_ticks():
        label = tick.label1
        if label.get_text():
            bboxes.append(label.get_window_extent(renderer=renderer))
    bboxes.sort(key=lambda bbox: bbox.x0)
    return any(left.x1 + padding_px > right.x0 for left, right in zip(bboxes, bboxes[1:]))


def apply_adaptive_xtick_labels(fig: object, ax: object, labels: Sequence[str]) -> None:
    one_line_labels = [str(label) for label in labels]
    ax.set_xticklabels(one_line_labels, rotation=0, ha="center")
    if not xtick_labels_overlap(fig, ax):
        return

    two_line_labels = [two_line_method_label(label) for label in one_line_labels]
    ax.set_xticklabels(two_line_labels, rotation=0, ha="center")
    if not xtick_labels_overlap(fig, ax):
        return

    ax.set_xticklabels(one_line_labels, rotation=45, ha="right")


def coverage_ylim(method_values: Dict[str, List[float]], target: Optional[float]) -> Optional[Tuple[float, float]]:
    finite_values: List[float] = []
    for vals in method_values.values():
        for value in vals:
            try:
                x = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(x):
                finite_values.append(x)
    if target is not None:
        try:
            t = float(target)
        except (TypeError, ValueError):
            t = float("nan")
        if math.isfinite(t):
            finite_values.append(t)
    if not finite_values:
        return None

    low_ref = min(finite_values)
    gap_to_top = max(0.0, 1.0 - low_ref)
    lower_padding = max(0.20, 1.80 * gap_to_top)
    lo = max(0.0, low_ref - lower_padding)
    return lo, 1.03


def xlsx_col_name(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        name = chr(65 + rem) + name
    return name


def write_xlsx(path: Path, rows: Sequence[Dict[str, object]], sheet_name: str = "summary") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in headers:
                headers.append(key)
    table = [headers] + [[row.get(h, "") for h in headers] for row in rows]

    def cell_xml(value: object, row_idx: int, col_idx: int) -> str:
        ref = f"{xlsx_col_name(col_idx)}{row_idx + 1}"
        if value is None:
            return f'<c r="{ref}"/>'
        if isinstance(value, bool):
            return f'<c r="{ref}" t="b"><v>{1 if value else 0}</v></c>'
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
            return f'<c r="{ref}"><v>{value}</v></c>'
        text = escape(str(value))
        return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'

    sheet_rows = []
    for r_idx, values in enumerate(table):
        cells = "".join(cell_xml(value, r_idx, c_idx) for c_idx, value in enumerate(values))
        sheet_rows.append(f'<row r="{r_idx + 1}">{cells}</row>')
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(sheet_rows)}</sheetData></worksheet>'
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{escape(sheet_name)}" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '</Relationships>'
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '</Types>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def xlsx_column_index(cell_ref: str) -> int:
    col = 0
    for ch in cell_ref:
        if not ch.isalpha():
            break
        col = col * 26 + (ord(ch.upper()) - ord("A") + 1)
    return col - 1


def parse_xlsx_scalar(text: Optional[str]) -> object:
    if text is None or text == "":
        return ""
    try:
        x = float(text)
    except ValueError:
        return text
    if math.isfinite(x) and x.is_integer():
        return int(x)
    return x


def read_xlsx(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path, "r") as zf:
        sheet_xml = zf.read("xl/worksheets/sheet1.xml")
    root = ET.fromstring(sheet_xml)
    table: List[List[object]] = []
    for row_el in root.findall(".//main:sheetData/main:row", ns):
        values: List[object] = []
        for cell_el in row_el.findall("main:c", ns):
            ref = str(cell_el.attrib.get("r", ""))
            col_idx = xlsx_column_index(ref)
            while len(values) <= col_idx:
                values.append("")
            cell_type = cell_el.attrib.get("t")
            if cell_type == "inlineStr":
                texts = [node.text or "" for node in cell_el.findall(".//main:t", ns)]
                values[col_idx] = "".join(texts)
            elif cell_type == "b":
                v = cell_el.find("main:v", ns)
                values[col_idx] = (v is not None and v.text == "1")
            else:
                v = cell_el.find("main:v", ns)
                values[col_idx] = parse_xlsx_scalar(None if v is None else v.text)
        table.append(values)
    if not table:
        return []
    headers = [str(value) for value in table[0]]
    rows: List[Dict[str, object]] = []
    for values in table[1:]:
        row = {header: (values[idx] if idx < len(values) else "") for idx, header in enumerate(headers)}
        if any(value != "" for value in row.values()):
            rows.append(row)
    return rows


def plot_points_or_boxplot(
    path: Path,
    title: str,
    ylabel: str,
    method_values: Dict[str, List[float]],
    *,
    boxplot: bool,
    target: Optional[float] = None,
    coverage_scale: bool = False,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    labels = [label for label, vals in method_values.items() if vals]
    values = [method_values[label] for label in labels]
    fig, ax = plt.subplots(figsize=(max(8, 0.8 * len(labels)), 4.8))
    if not labels:
        ax.text(0.5, 0.5, "No completed methods", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
    elif boxplot:
        ax.boxplot(values, showmeans=False)
        ax.set_xticks(list(range(1, len(labels) + 1)))
    else:
        xs = list(range(1, len(labels) + 1))
        ys = [
            (sum(float(v) for v in vals if math.isfinite(float(v))) / len([v for v in vals if math.isfinite(float(v))]))
            if any(math.isfinite(float(v)) for v in vals)
            else float("nan")
            for vals in values
        ]
        ax.scatter(xs, ys, s=55)
        ax.set_xticks(xs)
    if labels:
        apply_adaptive_xtick_labels(fig, ax, labels)
    if target is not None and math.isfinite(float(target)):
        ax.axhline(float(target), color="red", linestyle="--", linewidth=1.4)
    if coverage_scale:
        ylim = coverage_ylim(method_values, target)
        if ylim is not None:
            ax.set_ylim(*ylim)
    if title:
        ax.set_title(title)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(axis="x", labelsize=12)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_average_length_lines(
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    x_values: Sequence[object],
    method_series: Dict[str, List[Optional[float]]],
    *,
    legend_loc: str = "best",
    show_legend: bool = True,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plotted_series = [
        (label, [float(y) if y is not None and math.isfinite(float(y)) else float("nan") for y in ys_raw])
        for label, ys_raw in method_series.items()
    ]
    plotted_series = [(label, ys) for label, ys in plotted_series if not all(math.isnan(y) for y in ys)]
    plot_height = min(6.2, max(4.8, 4.2 + 0.12 * len(plotted_series)))
    plot_width = 1.5 * plot_height
    fig, ax = plt.subplots(figsize=(plot_width, plot_height))
    xs = list(range(len(x_values)))
    for label, ys in plotted_series:
        ax.plot(xs, ys, marker="o", linewidth=1.6, markersize=4.5, label=label)
    ax.set_xticks(xs)
    ax.set_xticklabels([display_value(value) for value in x_values])
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(axis="x", labelsize=12)
    if title:
        ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    if handles and show_legend:
        ax.legend(
            handles,
            labels,
            fontsize=12,
            ncol=1,
            loc=legend_loc,
            framealpha=0.9,
            borderaxespad=0.45,
        )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def setting_value_key(value: object) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isfinite(x):
        return f"{x:.12g}"
    return str(value)


def sorted_axis_values(values: Iterable[object]) -> List[object]:
    unique: Dict[str, object] = {}
    for value in values:
        unique.setdefault(setting_value_key(value), value)

    def sort_key(item: object) -> Tuple[int, float, str]:
        try:
            x = float(item)
        except (TypeError, ValueError):
            return (1, 0.0, str(item))
        return (0, x, str(item))

    return sorted(unique.values(), key=sort_key)


def plot_length_boxplots_by_axis(
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    rows: Sequence[Dict[str, object]],
    *,
    varying_key: str,
    methods: Sequence[Method],
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    method_order = method_order_from_rows(rows, methods)
    x_values = sorted_axis_values(
        row.get(varying_key)
        for row in rows
        if str(row.get("row_type", "")) == "replicate" and row.get(varying_key, "") != ""
    )
    x_keys = [setting_value_key(value) for value in x_values]
    data: Dict[Tuple[str, str], List[float]] = {(x_key, label): [] for x_key in x_keys for label in method_order}
    for row in rows:
        if str(row.get("row_type", "")) != "replicate":
            continue
        label = str(row.get("method", ""))
        if label not in method_order or varying_key not in row:
            continue
        length = to_float(row.get("interval_length"))
        if length is None:
            length = to_float(row.get("certified_length"))
        if length is None:
            continue
        data.setdefault((setting_value_key(row[varying_key]), label), []).append(float(length))

    used_methods = [
        label for label in method_order
        if any(data.get((x_key, label), []) for x_key in x_keys)
    ]
    width = min(14.0, max(7.0, 4.8 + 0.75 * max(1, len(x_values))))
    height = min(8.0, max(4.8, 4.2 + 0.08 * len(used_methods)))
    fig, ax = plt.subplots(figsize=(width, height))
    if not x_values or not used_methods:
        ax.text(0.5, 0.5, "No completed lengths", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
    else:
        colors = plt.get_cmap("tab20").colors
        group_width = 0.82
        box_width = min(0.16, group_width / max(1, len(used_methods)) * 0.82)
        offsets = [
            -group_width / 2.0 + (idx + 0.5) * group_width / len(used_methods)
            for idx in range(len(used_methods))
        ]
        for method_idx, label in enumerate(used_methods):
            vals: List[List[float]] = []
            positions: List[float] = []
            for x_idx, x_key in enumerate(x_keys):
                cell_values = data.get((x_key, label), [])
                if cell_values:
                    vals.append(cell_values)
                    positions.append(float(x_idx) + offsets[method_idx])
            if not vals:
                continue
            boxes = ax.boxplot(
                vals,
                positions=positions,
                widths=box_width,
                patch_artist=True,
                showmeans=False,
                manage_ticks=False,
            )
            color = colors[method_idx % len(colors)]
            for patch in boxes["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.65)
                patch.set_edgecolor(color)
            for part in ("whiskers", "caps", "medians", "fliers"):
                for artist in boxes.get(part, []):
                    artist.set_color(color)
                    if part == "fliers":
                        artist.set_markeredgecolor(color)
                        artist.set_alpha(0.45)
        ax.set_xticks(list(range(len(x_values))))
        ax.set_xticklabels([display_value(value) for value in x_values])
        handles = [
            Patch(facecolor=colors[idx % len(colors)], edgecolor=colors[idx % len(colors)], alpha=0.65, label=label)
            for idx, label in enumerate(used_methods)
        ]
        if handles:
            ax.legend(
                handles=handles,
                fontsize=8,
                ncol=1,
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                borderaxespad=0.0,
            )
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def method_series_from_summary_rows(
    rows: Sequence[Dict[str, object]],
    *,
    varying_key: str,
    methods: Sequence[Method],
) -> Tuple[List[object], Dict[str, List[Optional[float]]]]:
    method_order = method_order_from_rows(rows, methods)
    x_values = sorted_axis_values(
        row.get(varying_key)
        for row in rows
        if str(row.get("row_type", "")) == "summary" and row.get(varying_key, "") != ""
    )
    x_keys = [setting_value_key(value) for value in x_values]
    lookup: Dict[Tuple[str, str], Optional[float]] = {}
    for row in rows:
        if str(row.get("row_type", "")) != "summary":
            continue
        label = str(row.get("method", ""))
        if label not in method_order or varying_key not in row:
            continue
        lookup[(setting_value_key(row[varying_key]), label)] = to_float(row.get("average_interval_length"))
    series = {
        label: [lookup.get((x_key, label)) for x_key in x_keys]
        for label in method_order
    }
    return x_values, series


def method_series_from_replicate_rows(
    rows: Sequence[Dict[str, object]],
    *,
    varying_key: str,
    methods: Sequence[Method],
    value_getter: Callable[[Dict[str, object]], Optional[float]],
) -> Tuple[List[object], Dict[str, List[Optional[float]]]]:
    """Average a replicate-level scalar by axis setting and method."""
    method_order = method_order_from_rows(rows, methods)
    x_values = sorted_axis_values(
        row.get(varying_key)
        for row in rows
        if str(row.get("row_type", "")) == "replicate" and row.get(varying_key, "") != ""
    )
    x_keys = [setting_value_key(value) for value in x_values]
    values: Dict[Tuple[str, str], List[float]] = {}
    for row in rows:
        if str(row.get("row_type", "")) != "replicate":
            continue
        label = str(row.get("method", ""))
        if label not in method_order or varying_key not in row:
            continue
        value = value_getter(row)
        if value is None or not math.isfinite(float(value)):
            continue
        key = (setting_value_key(row[varying_key]), label)
        values.setdefault(key, []).append(float(value))
    return x_values, {
        label: [
            (sum(cell_values) / len(cell_values)) if (cell_values := values.get((x_key, label))) else None
            for x_key in x_keys
        ]
        for label in method_order
    }


def method_order_from_rows(rows: Sequence[Dict[str, object]], methods: Sequence[Method]) -> List[str]:
    order: List[str] = []

    def add(label: object) -> None:
        text = str(label)
        if text and text not in order:
            order.append(text)

    for row in rows:
        add(row.get("method", ""))
    for method in methods:
        add(method_label(method))
    return order


def current_method_labels(methods: Sequence[Method]) -> set[str]:
    return {method_label(method) for method in methods}


def row_matches_update_target(
    row: Dict[str, object],
    *,
    experiment: str,
    method_labels: set[str],
    n_reps: Optional[int] = None,
    setting: Optional[Dict[str, object]] = None,
    setting_keys: Sequence[str] = (),
) -> bool:
    if str(row.get("method", "")) not in method_labels:
        return False
    if str(row.get("experiment", "")) != experiment:
        return False
    if n_reps is not None:
        try:
            row_n = int(float(row.get("N", -1)))
        except (TypeError, ValueError):
            row_n = -1
        if row_n != int(n_reps):
            return False
    if setting is not None:
        for key in setting_keys:
            if key not in row or row.get(key, "") == "":
                return False
            if setting_value_key(row.get(key)) != setting_value_key(setting.get(key)):
                return False
    return True


def replace_existing_method_rows(
    existing_rows: Sequence[Dict[str, object]],
    replacement_rows: Sequence[Dict[str, object]],
    *,
    experiment: str,
    methods: Sequence[Method],
    n_reps: Optional[int] = None,
    setting: Optional[Dict[str, object]] = None,
    setting_keys: Sequence[str] = (),
) -> Tuple[List[Dict[str, object]], int]:
    labels = current_method_labels(methods)
    kept: List[Dict[str, object]] = []
    removed = 0
    for row in existing_rows:
        if row_matches_update_target(
            row,
            experiment=experiment,
            method_labels=labels,
            n_reps=n_reps,
            setting=setting,
            setting_keys=setting_keys,
        ):
            removed += 1
            continue
        kept.append(dict(row))
    return [*kept, *replacement_rows], removed



def deduplicate_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Keep one row per logical result key, preferring the latest row."""
    keyed: Dict[Tuple[object, ...], Dict[str, object]] = {}
    order: List[Tuple[object, ...]] = []
    for row in rows:
        row_type = str(row.get("row_type", ""))
        if row_type == "summary":
            key_fields = (
                "row_type", "experiment", "functional", "method", "output_mode",
                "optimization_case", "N", "N_data", "N_mask", "N_len",
                "n", "m", "p_obs", "r", "r_fraction", "n_sub",
                "logistic_tau", "row_hetero_probs", "group_columns_choice",
                "interval_endpoint",
            )
        else:
            key_fields = (
                "row_type", "experiment", "functional", "method", "output_mode",
                "optimization_case", "replicate_index", "data_index", "mask_index",
                "n", "m", "p_obs", "r", "r_fraction",
                "n_sub", "logistic_tau", "row_hetero_probs",
                "group_columns_choice", "interval_endpoint",
            )
        key = tuple(setting_value_key(row.get(field, "")) for field in key_fields)
        if key not in keyed:
            order.append(key)
        keyed[key] = dict(row)
    return [keyed[key] for key in order]


def existing_replicate_rows_for_target(
    existing_rows: Sequence[Dict[str, object]],
    *,
    experiment: str,
    methods: Sequence[Method],
    setting: Optional[Dict[str, object]] = None,
    setting_keys: Sequence[str] = (),
) -> List[Dict[str, object]]:
    labels = current_method_labels(methods)
    return [
        dict(row)
        for row in existing_rows
        if str(row.get("row_type", "")) == "replicate"
        and row_matches_update_target(
            row,
            experiment=experiment,
            method_labels=labels,
            setting=setting,
            setting_keys=setting_keys,
        )
    ]


def completed_index_keys(
    rows: Sequence[Dict[str, object]],
    methods: Sequence[Method],
    index_fields: Sequence[str],
) -> set[Tuple[object, ...]]:
    labels = current_method_labels(methods)
    seen: Dict[Tuple[object, ...], set[str]] = {}
    for row in rows:
        if str(row.get("row_type", "")) != "replicate":
            continue
        label = str(row.get("method", ""))
        if label not in labels:
            continue
        key = tuple(setting_value_key(row.get(field, "")) for field in index_fields)
        seen.setdefault(key, set()).add(label)
    return {key for key, got in seen.items() if labels.issubset(got)}
def numeric_values_by_method(
    rows: Sequence[Dict[str, object]],
    *,
    column: str,
    experiment: str,
) -> Dict[str, List[float]]:
    values: Dict[str, List[float]] = {}
    for row in rows:
        if str(row.get("experiment", "")) != experiment:
            continue
        label = str(row.get("method", ""))
        if not label:
            continue
        value = to_float(row.get(column))
        if value is None:
            continue
        values.setdefault(label, []).append(float(value))
    return values


def length_values_by_method(rows: Sequence[Dict[str, object]], *, experiment: str) -> Dict[str, List[float]]:
    values: Dict[str, List[float]] = {}
    for row in rows:
        if str(row.get("experiment", "")) != experiment:
            continue
        row_type = str(row.get("row_type", ""))
        if row_type and row_type != "replicate":
            continue
        label = str(row.get("method", ""))
        if not label:
            continue
        length = to_float(row.get("interval_length"))
        if length is None:
            length = to_float(row.get("certified_length"))
        if length is None:
            continue
        values.setdefault(label, []).append(float(length))
    return values


def new_setting_fields(setting: Dict[str, object]) -> Dict[str, object]:
    fields = {key: setting[key] for key in grid_keys(setting)}
    if str(setting.get("missing_type", "homogeneous")).strip().lower() == "heterogeneous":
        fields["hetero_model"] = setting.get("hetero_model", "logistic")
        if str(setting.get("hetero_model", "logistic")).strip().lower() == "logistic":
            fields["logistic_tau"] = setting.get("logistic_tau")
            fields["logistic_hetero_a"] = setting.get("logistic_hetero_a", 0.5)
            fields["MLE_lambda"] = setting.get("MLE_lambda", 0.0)
    fields["r_mode"] = r_mode(setting)
    fields["calibration_split_ratio"] = setting.get("calibration_split_ratio", 0.5)
    return fields
