#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OMR Sheet Reader - CustomTkinter GUI
===================================

Three tabs:

  1. Scan          - choose a folder/image, optional template + rules, run the
                     backend pipeline, show every sheet in a results table and
                     export the pipe-delimited TXT file.
  2. Template      - load one sheet, mouse-drag ROIs (OMR grid / printed serial
                     / barcode) on the perspective-aligned image and save a
                     template JSON that ``omr_sheet_reader.load_template`` reads.
  3. Validation    - define field rules, cross-field conditions and row-level
                     flags; save them to a rules JSON used by the backend.

The GUI only orchestrates ``omr_sheet_reader``; all image processing lives in
that module so the CLI and GUI produce identical results.

Usage:
    py -3 omr_gui.py
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import queue
import sys
import tempfile
import threading
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import customtkinter as ctk

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import omr_sheet_reader as backend  # noqa: E402

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

DEFAULT_TEMPLATE = os.path.join(_HERE, "omr_template.json")
DEFAULT_RULES = os.path.join(_HERE, "omr_rules.json")
DEFAULT_OUTPUT = os.path.join(_HERE, "omr_results.txt")

CONDITION_OPS: Tuple[str, ...] = (
    "equals", "not_equals", "contains", "in", "starts_with", "ends_with",
    ">", ">=", "<", "<=",
)
KIND_COLORS = {"grid": "#00c853", "printed": "#ff9800", "barcode": "#e040fb",
               "mcq": "#2196f3"}
TOOL_TO_KIND = {"OMR Grid": "grid", "MCQ Grid": "mcq",
                "Printed Serial": "printed", "Barcode": "barcode"}

CANVAS_W, CANVAS_H = 560, 760

OUTPUT_FORMATS: Tuple[str, ...] = ("txt", "json", "csv")
# Fallback columns used when no template is loaded.
OUTPUT_COLUMNS: Tuple[str, ...] = (
    "serial", "answers", "file", "status", "flags",
)
TREE_FONT = ("Consolas", 12)

FIELD_RULE_SPECS = [
    ("field", "Field", "combo", "", None),       # filled dynamically from template
    ("label", "Display label", "text", "", None),
    ("enabled", "Enabled", "check", True, None),
    ("required", "Required (not empty)", "check", False, None),
    ("expected", "Expected value", "text", "", None),
    ("allowed", "Allowed digits (e.g. 0123456789)", "text", "", None),
    ("min_length", "Min length", "text", "", None),
    ("max_length", "Max length", "text", "", None),
    ("min_value", "Min numeric value", "text", "", None),
    ("max_value", "Max numeric value", "text", "", None),
]

CONDITION_SPECS = [
    ("enabled", "Enabled", "check", True, None),
    ("if_field", "IF field", "combo", "", None),   # filled dynamically from template
    ("if_op", "IF operator", "combo", "equals", CONDITION_OPS),
    ("if_value", "IF value", "text", "", None),
    ("then_field", "THEN field", "combo", "", None),  # filled dynamically from template
    ("then_op", "THEN operator", "combo", "equals", CONDITION_OPS),
    ("then_value", "THEN value", "text", "", None),
    ("message", "Flag message (blank = auto)", "text", "", None),
]

ROW_FLAG_SPECS = [
    ("barcode_unreadable", "Flag when barcode is unreadable"),
    ("serial_fallback", "Flag when serial came from the filename fallback"),
    ("serial_low_confidence", "Flag when serial OCR confidence is low"),
    ("duplicate_serial", "Flag duplicate serials across the batch"),
]


def _style_treeview(tree: ttk.Treeview) -> None:
    style = ttk.Style()
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure("Treeview", background="#242424", fieldbackground="#242424",
                    foreground="#f2f2f2", rowheight=30, borderwidth=0,
                    font=TREE_FONT)
    style.configure("Treeview.Heading", background="#3a3a3a",
                    foreground="#ffffff", relief="flat",
                    font=("Consolas", 12, "bold"))
    style.map("Treeview", background=[("selected", "#3a6ea5")])


def _autosize_tree_columns(tree: ttk.Treeview, max_width: int = 520) -> None:
    """Resize each Treeview column to fit its heading and current values."""
    font = tkfont.Font(font=TREE_FONT)
    for col in tree["columns"]:
        texts = [str(tree.heading(col, "text") or col)]
        for item in tree.get_children():
            value = tree.set(item, col)
            if value:
                texts.append(str(value))
        # Measure only a handful of long cells (flags can be very wide).
        measured = sorted((font.measure(t) for t in texts), reverse=True)[:8]
        width = max(measured, default=60) + 18
        heading = str(tree.heading(col, "text") or col)
        tree.column(col, width=max(64, min(width, max_width)),
                    minwidth=64, anchor="w", stretch=False)


class OutputColumnsDialog(ctk.CTkToplevel):
    """Choose which result columns to export and in what order."""

    def __init__(self, master: ctk.CTk, selected: Sequence[str]) -> None:
        super().__init__(master)
        self.title("Output columns")
        self.geometry("520x440")
        self.resizable(False, False)
        self.transient(master)
        self.grab_set()
        self.result: Optional[List[str]] = None

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=14, pady=(14, 6))
        ctk.CTkLabel(body, text="Available").grid(row=0, column=0)
        ctk.CTkLabel(body, text="Export order").grid(row=0, column=2)
        opts = dict(height=12, width=24, bg="#242424", fg="#f2f2f2",
                    selectbackground="#3a6ea5", highlightthickness=0,
                    font=("Consolas", 11), exportselection=False)
        self.available = tk.Listbox(body, **opts)
        self.chosen = tk.Listbox(body, **opts)
        self.available.grid(row=1, column=0, sticky="nsew", pady=4)
        self.chosen.grid(row=1, column=2, sticky="nsew", pady=4)
        available_cols = master.output_columns if hasattr(master, 'output_columns') else OUTPUT_COLUMNS
        for name in available_cols:
            if name not in selected:
                self.available.insert("end", name)
        for name in selected:
            if name in available_cols:
                self.chosen.insert("end", name)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(2, weight=1)
        body.rowconfigure(1, weight=1)

        mid = ctk.CTkFrame(body, fg_color="transparent")
        mid.grid(row=1, column=1, padx=8)
        ctk.CTkButton(mid, text="Add >", width=90,
                      command=self._add).pack(pady=4)
        ctk.CTkButton(mid, text="< Remove", width=90,
                      command=self._remove).pack(pady=4)
        ctk.CTkButton(mid, text="Up", width=90,
                      command=lambda: self._move(-1)).pack(pady=4)
        ctk.CTkButton(mid, text="Down", width=90,
                      command=lambda: self._move(1)).pack(pady=4)

        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.pack(fill="x", padx=14, pady=12)
        ctk.CTkButton(buttons, text="Cancel", width=100,
                      command=self.destroy).pack(side="right", padx=6)
        ctk.CTkButton(buttons, text="Save", width=100,
                      command=self._save).pack(side="right")

    def _add(self) -> None:
        for index in list(self.available.curselection()):
            name = self.available.get(index)
            self.available.delete(index)
            self.chosen.insert("end", name)

    def _remove(self) -> None:
        for index in reversed(list(self.chosen.curselection())):
            name = self.chosen.get(index)
            self.chosen.delete(index)
            self.available.insert("end", name)

    def _move(self, delta: int) -> None:
        selection = list(self.chosen.curselection())
        if not selection:
            return
        index = selection[0]
        target = index + delta
        if target < 0 or target >= self.chosen.size():
            return
        name = self.chosen.get(index)
        self.chosen.delete(index)
        self.chosen.insert(target, name)
        self.chosen.selection_clear(0, "end")
        self.chosen.selection_set(target)

    def _save(self) -> None:
        self.result = list(self.chosen.get(0, "end"))
        self.destroy()


class FormDialog(ctk.CTkToplevel):
    """Simple generated form used for rule / condition editing."""

    def __init__(self, master: ctk.CTk, title: str,
                 specs: Sequence[Tuple[str, str, str, Any, Any]],
                 initial: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(master)
        self.title(title)
        self.geometry("540x620")
        self.resizable(False, False)
        self.transient(master)
        self.grab_set()
        self.result: Optional[Dict[str, Any]] = None
        self._vars: Dict[str, Any] = {}

        scroll = ctk.CTkScrollableFrame(self, label_text=title)
        scroll.pack(fill="both", expand=True, padx=14, pady=(14, 6))

        initial = initial or {}
        for key, label, kind, default, options in specs:
            row = ctk.CTkFrame(scroll, fg_color="transparent")
            row.pack(fill="x", pady=3)
            ctk.CTkLabel(row, text=label, width=190, anchor="w").pack(side="left")
            value = initial.get(key, default)
            if kind == "check":
                var = tk.BooleanVar(value=bool(value))
                ctk.CTkCheckBox(row, text="", variable=var, width=26).pack(side="left")
            elif kind == "combo":
                var = tk.StringVar(value=str(value))
                ctk.CTkComboBox(row, variable=var, values=list(options or ()),
                                width=280).pack(side="left")
            else:
                var = tk.StringVar(value="" if value is None else str(value))
                ctk.CTkEntry(row, textvariable=var, width=280).pack(side="left")
            self._vars[key] = var

        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.pack(fill="x", padx=14, pady=12)
        ctk.CTkButton(buttons, text="Cancel", command=self.destroy,
                      width=100).pack(side="right", padx=6)
        ctk.CTkButton(buttons, text="Save", command=self._save,
                      width=100).pack(side="right")

    def _save(self) -> None:
        self.result = {
            key: var.get() for key, var in self._vars.items()
        }
        self.destroy()


class DetailDialog(ctk.CTkToplevel):
    """Read-only JSON view of a single sheet result."""

    def __init__(self, master: ctk.CTk, title: str, payload: Dict[str, Any]) -> None:
        super().__init__(master)
        self.title(title)
        self.geometry("780x720")
        self.transient(master)
        text = ctk.CTkTextbox(self, wrap="none")
        text.pack(fill="both", expand=True, padx=12, pady=12)
        text.insert("1.0", json.dumps(payload, indent=2, ensure_ascii=False))
        text.configure(state="disabled")
        ctk.CTkButton(self, text="Close", command=self.destroy).pack(pady=(0, 12))


class OMRGui(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("OMR Sheet Reader")
        self.geometry("1320x860")
        self.minsize(1080, 720)

        self.msg_queue: "queue.Queue[Any]" = queue.Queue()
        self.results: List[Dict[str, Any]] = []
        self.last_options: Dict[str, Any] = {}
        self.running = False
        self.current_template_path: Optional[str] = None
        self.image_path: Optional[str] = None

        # Dynamic columns built from the loaded template
        self.fields: List[str] = []          # template field keys in order
        self.output_columns: List[str] = []  # all available export columns
        self.default_columns: str = ""       # comma-separated default export columns
        self._columns_from_template: bool = False
        self._init_default_columns()

        # template designer state
        self.warped: Optional[np.ndarray] = None
        self.image_name = ""
        self.regions: List[Dict[str, Any]] = []
        self.temp_rect: Optional[Tuple[int, int, int, int]] = None
        self.drag_start: Optional[Tuple[int, int]] = None
        self.tpl_sx = self.tpl_sy = 1.0
        self.tpl_img_w = self.tpl_img_h = 1
        self.zoom = 1.0
        self.temp_item: Optional[int] = None
        self.tpl_photo: Optional[ImageTk.PhotoImage] = None

        tabs = ctk.CTkTabview(self)
        tabs.pack(fill="both", expand=True, padx=12, pady=12)
        self.tabs = tabs
        self.scan_tab = tabs.add("Scan")
        self.template_tab = tabs.add("Template Designer")
        self.rules_tab = tabs.add("Validation & Conditions")

        self._build_scan_tab()
        self._build_template_tab()
        self._build_rules_tab()

        self.after(120, self._drain_queue)
        self.after(200, self._load_default_rules_silent)

    # ---- multiple-bubble setting helpers -------------------------------
    @staticmethod
    def _parse_multi_text(value: Any) -> str:
        """Normalise the 'Allow multiple' entry to default/yes/no/1,0,..."""
        token = str(value if value is not None else "").strip().lower()
        if token in ("", "default", "auto"):
            return "default"
        if token in ("yes", "y", "true", "1", "all", "darkest"):
            return "yes"
        if token in ("no", "n", "false", "0", "none", "unique"):
            return "no"
        parts = [p.strip() for p in token.replace(";", ",").split(",") if p.strip()]
        if parts and all(p in ("0", "1", "yes", "no", "y", "n", "true", "false")
                         for p in parts):
            return ",".join("1" if p in ("1", "yes", "y", "true") else "0"
                            for p in parts)
        raise ValueError("Use yes, no, or a comma-separated 1/0 list per column")

    @staticmethod
    def _multi_to_text(value: Any) -> str:
        if value is None:
            return "default"
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, (list, tuple)):
            return ",".join("1" if v else "0" for v in value)
        try:
            return OMRGui._parse_multi_text(value)
        except ValueError:
            return "default"

    @staticmethod
    def _multi_to_json(text: str) -> Optional[Any]:
        value = OMRGui._parse_multi_text(text)
        if value == "default":
            return None
        if value == "yes":
            return True
        if value == "no":
            return False
        return [part == "1" for part in value.split(",")]

    # ------------------------------------------------------------------
    # Dynamic column building from template
    # ------------------------------------------------------------------
    def _init_default_columns(self) -> None:
        """Initialise columns before a template is loaded."""
        self.fields = []
        self.output_columns = list(OUTPUT_COLUMNS)
        self.default_columns = ",".join(self.output_columns)
        self._columns_from_template = False

    def _build_columns_from_template(self, specs) -> None:
        """Rebuild export columns from the loaded template's field specs.

        Column order: serial (if any), then grid fields in template order,
        then barcode, answers, file, status, flags.
        """
        grid_keys = [s.key for s in specs if s.roi and s.cols > 0]
        has_serial = any(
            s.hw_roi and ("serial" in s.key.lower() or "serial" in s.name.lower())
            for s in specs
        )
        has_barcode = any(s.key == "barcode" for s in specs)

        self.fields = list(grid_keys)
        columns: List[str] = []
        if has_serial:
            columns.append("serial")
        columns.extend(grid_keys)
        if has_barcode:
            columns.append("barcode")
        columns.extend(["answers", "file", "status", "flags"])

        self.output_columns = columns
        # Default to all template-derived columns (not hardcoded).
        self.default_columns = ",".join(columns)
        self._columns_from_template = True

    def _sync_columns_with_template(self) -> None:
        """Called when a template is selected: refresh available export columns."""
        template_path = self.template_var.get().strip()
        if not template_path or not os.path.exists(template_path):
            self._init_default_columns()
        else:
            try:
                specs, barcode_roi, mode = backend.load_template(
                    template_path, target_size=backend.TARGET_SIZE)
                self._build_columns_from_template(specs)
                # Show the template name in the scan tab for feedback
                if hasattr(self, 'tpl_info_var'):
                    name = os.path.basename(template_path)
                    self.tpl_info_var.set(
                        f"Loaded: {name}  |  {len(specs)} field(s)  |  "
                        f"multiple bubbles: {mode}")
            except Exception as exc:
                self._init_default_columns()
                messagebox.showerror(
                    "Template load failed",
                    f"Could not read template:\\n{template_path}\\n\\n{exc}",
                    parent=self)
        self.columns_var.set(self.default_columns)
        self._rebuild_result_tree()
        self._set_tree_headings()

    def _sync_columns_from_results(self, results: Sequence[Dict[str, Any]]) -> None:
        """If no template defined the columns, derive them from scan results."""
        if self._columns_from_template or not results:
            return
        grid_keys: List[str] = []
        has_serial = False
        has_barcode = False
        for result in results:
            if str(result.get("serial", "") or "").strip():
                has_serial = True
            if str(result.get("barcode", "") or "").strip():
                has_barcode = True
            for f in result.get("fields", []):
                key = str(f.get("key", "") or "").strip()
                if not key:
                    continue
                name = str(f.get("name", "") or "")
                is_serial = bool(f.get("hw_roi")) and not f.get("roi") and (
                    "serial" in key.lower() or "serial" in name.lower())
                if is_serial:
                    has_serial = True
                    continue
                if key == "barcode":
                    has_barcode = True
                    continue
                if f.get("roi") and key not in grid_keys:
                    grid_keys.append(key)
        columns: List[str] = []
        if has_serial:
            columns.append("serial")
        columns.extend(grid_keys)
        if has_barcode:
            columns.append("barcode")
        columns.extend(["answers", "file", "status", "flags"])
        if not columns or columns == self.output_columns:
            return
        self.fields = list(grid_keys)
        self.output_columns = columns
        self.default_columns = ",".join(columns)
        self.columns_var.set(self.default_columns)
        self._rebuild_result_tree()
        self._set_tree_headings()

    # ------------------------------------------------------------------
    # Scan tab
    # ------------------------------------------------------------------
    def _build_scan_tab(self) -> None:
        parent = self.scan_tab
        top = ctk.CTkFrame(parent)
        top.pack(fill="x", padx=12, pady=(12, 6))

        self.target_var = tk.StringVar()
        self.output_var = tk.StringVar(value=DEFAULT_OUTPUT)
        self.format_var = tk.StringVar(value="txt")
        self.columns_var = tk.StringVar(value=self.default_columns)
        self.template_var = tk.StringVar()
        self.rules_var = tk.StringVar()
        self.ocr_var = tk.StringVar(value="easyocr")
        self.fill_var = tk.StringVar(value=str(backend.FILL_THRESHOLD))
        self.partial_var = tk.StringVar(value=str(backend.PARTIAL_THRESHOLD))
        self.dominance_var = tk.StringVar(value=str(backend.PARTIAL_DOMINANCE))
        self.ink_min_var = tk.StringVar(value=str(backend.PARTIAL_INK_MIN))
        self.debug_var = tk.BooleanVar(value=False)

        def path_row(master: ctk.CTkFrame, row: int, label: str,
                     variable: tk.StringVar, command: Any, wide: bool = False) -> None:
            ctk.CTkLabel(master, text=label, width=120, anchor="w").grid(
                row=row, column=0, padx=(12, 4), pady=5, sticky="w")
            ctk.CTkEntry(master, textvariable=variable, width=520).grid(
                row=row, column=1, padx=4, pady=5, sticky="ew")
            ctk.CTkButton(master, text="Browse" if not wide else "Select",
                          command=command, width=90).grid(
                row=row, column=2, padx=(4, 12), pady=5)

        path_row(top, 0, "Folder / image", self.target_var,
                 lambda: self._pick_target())
        path_row(top, 1, "Output file", self.output_var,
                 lambda: self._pick_save(self.output_var, "Output file",
                                         "." + self.format_var.get()))
        path_row(top, 2, "Template JSON", self.template_var,
                 lambda: self._pick_open(self.template_var, "Template JSON", ".json"))
        path_row(top, 3, "Validation rules", self.rules_var,
                 lambda: self._pick_open(self.rules_var, "Rules JSON", ".json"))
        self.tpl_info_var = tk.StringVar(value="No template loaded")
        ctk.CTkLabel(top, textvariable=self.tpl_info_var, width=400,
                     anchor="w", text_color="gray70").grid(
            row=4, column=0, columnspan=3, padx=(12, 4), pady=(0, 8), sticky="w")
        ctk.CTkLabel(top, text="Export columns", width=120, anchor="w").grid(
            row=5, column=0, padx=(12, 4), pady=5, sticky="w")
        ctk.CTkEntry(top, textvariable=self.columns_var, width=520).grid(
            row=5, column=1, padx=4, pady=5, sticky="ew")
        ctk.CTkButton(top, text="Design", width=90,
                      command=self._edit_output_columns).grid(
            row=5, column=2, padx=(4, 12), pady=5)
        top.columnconfigure(1, weight=1)

        options = ctk.CTkFrame(parent)
        options.pack(fill="x", padx=12, pady=6)
        ctk.CTkLabel(options, text="Output", width=60).pack(
            side="left", padx=(12, 4))
        ctk.CTkComboBox(options, variable=self.format_var,
                        values=OUTPUT_FORMATS, width=90,
                        command=self._on_output_format_change).pack(
            side="left", padx=4)
        ctk.CTkLabel(options, text="OCR", width=60).pack(side="left", padx=(14, 4))
        ctk.CTkComboBox(options, variable=self.ocr_var,
                        values=("easyocr", "paddleocr", "none"),
                        width=120).pack(side="left", padx=4)
        for label, var, width in (("Fill", self.fill_var, 70),
                                  ("Partial", self.partial_var, 70),
                                  ("Dominance", self.dominance_var, 80),
                                  ("Ink min", self.ink_min_var, 70)):
            ctk.CTkLabel(options, text=label).pack(side="left", padx=(14, 4))
            ctk.CTkEntry(options, textvariable=var, width=width).pack(side="left")
        ctk.CTkCheckBox(options, text="Save debug images",
                        variable=self.debug_var).pack(side="left", padx=(18, 6))
        ctk.CTkButton(options, text="Open debug folder", width=130,
                      command=self._open_debug_folder).pack(side="left", padx=6)

        run_frame = ctk.CTkFrame(parent, fg_color="transparent")
        run_frame.pack(fill="x", padx=12, pady=8)
        self.start_button = ctk.CTkButton(
            run_frame, text="START SCAN", command=self._start_scan,
            height=42, font=ctk.CTkFont(size=15, weight="bold"), width=180)
        self.start_button.pack(side="left")
        self.progress = ctk.CTkProgressBar(run_frame, height=14)
        self.progress.pack(side="left", fill="x", expand=True, padx=14)
        self.progress.set(0)
        self.progress_label = ctk.CTkLabel(run_frame, text="Ready", width=250,
                                           anchor="w")
        self.progress_label.pack(side="left")

        # Pack the action row first, anchored to the bottom.  This keeps the
        # Export buttons visible when the window is resized or maximized;
        # the results table below takes whatever space is left over.
        bottom = ctk.CTkFrame(parent, fg_color="transparent")
        bottom.pack(side="bottom", fill="x", padx=12, pady=(0, 12))
        ctk.CTkButton(bottom, text="Export", command=self._export_records,
                      width=110).pack(side="left", padx=(0, 8))
        ctk.CTkButton(bottom, text="Export reviewed only",
                      command=self._export_reviewed_only,
                      width=170).pack(side="left", padx=8)
        ctk.CTkButton(bottom, text="View details", command=self._show_selected_detail,
                      width=130).pack(side="left", padx=8)
        ctk.CTkButton(bottom, text="Clear results", command=self._clear_results,
                      width=130).pack(side="left", padx=8)
        ctk.CTkLabel(bottom, text="Double-click a row for full details",
                     text_color="gray70").pack(side="right")

        self.tree_frame = ctk.CTkFrame(parent)
        self.tree_frame.pack(fill="both", expand=True, padx=12, pady=(4, 6))
        self._rebuild_result_tree()

    def _rebuild_result_tree(self) -> None:
        """Rebuild the results tree columns from self.output_columns."""
        # Destroy old tree + scrollbars if they exist
        for widget in self.tree_frame.winfo_children():
            widget.destroy()

        columns = tuple(self.output_columns if self.output_columns
                        else list(OUTPUT_COLUMNS))
        self.result_tree = ttk.Treeview(self.tree_frame, columns=columns,
                                        show="headings", height=12)
        # Default headings; callers can customise via _set_tree_headings()
        default_widths = {
            "file": 150, "serial": 90, "barcode": 130, "answers": 220,
            "status": 130, "flags": 420,
        }
        for col in columns:
            text = col.replace("_", " ").title()
            width = default_widths.get(col, 100)
            self.result_tree.heading(col, text=text)
            self.result_tree.column(col, width=width, anchor="w", stretch=False)
        _style_treeview(self.result_tree)
        vsb = ttk.Scrollbar(self.tree_frame, orient="vertical",
                            command=self.result_tree.yview)
        hsb = ttk.Scrollbar(self.tree_frame, orient="horizontal",
                            command=self.result_tree.xview)
        self.result_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.result_tree.grid(row=0, column=0, sticky="nsew",
                              padx=(6, 0), pady=(6, 0))
        vsb.grid(row=0, column=1, sticky="ns", padx=(0, 6), pady=6)
        hsb.grid(row=1, column=0, sticky="ew", padx=(6, 0), pady=(0, 6))
        self.tree_frame.grid_rowconfigure(0, weight=1)
        self.tree_frame.grid_columnconfigure(0, weight=1)
        # Re-bind here because a template change rebuilds the Treeview widget.
        self.result_tree.bind("<Double-1>", lambda _e: self._show_selected_detail())
        self.result_tree.bind("<MouseWheel>", self._on_tree_mousewheel)
        self.result_tree.bind("<Button-4>", self._on_tree_mousewheel)
        self.result_tree.bind("<Button-5>", self._on_tree_mousewheel)

        # Re-populate existing results after a column rebuild.
        for result in getattr(self, "results", []) or []:
            cells = self._result_cells(result)
            values = [cells.get(col, "") for col in self.result_tree["columns"]]
            self.result_tree.insert("", "end", values=values)
        if getattr(self, "results", None):
            self.after_idle(lambda: _autosize_tree_columns(self.result_tree))

    def _set_tree_headings(self) -> None:
        """Apply template-specific heading labels to result tree columns."""
        # Map common column names to friendly labels
        labels = {
            "serial": "Serial",
            "barcode": "Barcode",
            "answers": "MCQ/Extra",
            "status": "Status",
            "flags": "Flags",
            "file": "File",
        }
        for col in self.result_tree["columns"]:
            text = labels.get(col, col.replace("_", " ").title())
            self.result_tree.heading(col, text=text)

    def _pick_target(self) -> None:
        choice = messagebox.askquestion(
            "Input type", "Scan a FOLDER of sheets, or one IMAGE file?",
            parent=self)
        if choice == "yes":
            path = filedialog.askdirectory(parent=self, title="Select sheet folder")
        else:
            path = filedialog.askopenfilename(
                parent=self, title="Select sheet image",
                filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All", "*.*")])
        if path:
            self.target_var.set(path)

    def _pick_open(self, variable: tk.StringVar, title: str, ext: str) -> None:
        path = filedialog.askopenfilename(
            parent=self, title=title,
            filetypes=[(title, "*" + ext), ("All", "*.*")])
        if path:
            variable.set(path)
            if title == "Template JSON":
                self._sync_columns_with_template()
                self.columns_var.set(self.default_columns)

    def _pick_save(self, variable: tk.StringVar, title: str, ext: str) -> None:
        path = filedialog.asksaveasfilename(
            parent=self, title=title, defaultextension=ext,
            filetypes=[(title, "*" + ext), ("All", "*.*")])
        if path:
            variable.set(path)

    def _on_output_format_change(self, _value: str = "") -> None:
        current = self.output_var.get().strip()
        root, ext = os.path.splitext(current)
        if ext.lower() in (".txt", ".json", ".csv"):
            self.output_var.set(root + "." + self.format_var.get())

    def _edit_output_columns(self) -> None:
        dialog = OutputColumnsDialog(self, self._selected_columns())
        self.wait_window(dialog)
        if dialog.result is not None:
            self.columns_var.set(",".join(dialog.result))

    def _selected_columns(self) -> List[str]:
        seen: List[str] = []
        available = self.output_columns if self.output_columns else list(OUTPUT_COLUMNS)
        for token in self.columns_var.get().split(","):
            name = token.strip()
            if name in available and name not in seen:
                seen.append(name)
        return seen or list(available)

    def _result_cells(self, result: Dict[str, Any]) -> Dict[str, str]:
        """Map every export column name to its display/export value."""
        cells = backend.summary_line(result, include_flags=False).split("|")
        grid_keys = [f["key"] for f in result.get("fields", [])]
        names = ["serial"] + grid_keys + ["barcode", "answers"]
        values = {name: value for name, value in zip(names, cells)}
        values["file"] = os.path.basename(result.get("image", "") or "")
        values["status"] = str(result.get("status", "") or "")
        values["flags"] = "; ".join(result.get("validation_flags", []) or [])
        return values

    def _record_value(self, result: Dict[str, Any], column: str) -> str:
        return self._result_cells(result).get(column, "")

    def _export_records(self, records: Optional[List[Dict[str, Any]]] = None,
                        path: Optional[str] = None,
                        show_message: bool = True) -> None:
        rows = self.results if records is None else records
        if not rows:
            if show_message:
                messagebox.showinfo("Nothing to export",
                                    "Run a scan first.", parent=self)
            return
        fmt = self.format_var.get().strip().lower()
        if fmt not in OUTPUT_FORMATS:
            fmt = "txt"
        output = path or self.last_options.get("output") \
            or self.output_var.get().strip() or DEFAULT_OUTPUT
        root, ext = os.path.splitext(output)
        if ext.lower() not in ("." + f for f in OUTPUT_FORMATS):
            output = root + "." + fmt
        columns = self._selected_columns()
        try:
            folder = os.path.dirname(os.path.abspath(output))
            if folder:
                os.makedirs(folder, exist_ok=True)
            if fmt == "json":
                payload = [{col: self._record_value(row, col) for col in columns}
                           for row in rows]
                with open(output, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2, ensure_ascii=False)
            elif fmt == "csv":
                with open(output, "w", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(columns)
                    for row in rows:
                        writer.writerow([self._record_value(row, col)
                                         for col in columns])
            else:
                with open(output, "w", encoding="utf-8") as fh:
                    for row in rows:
                        fh.write("|".join(self._record_value(row, col)
                                          for col in columns) + "\n")
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc), parent=self)
            return
        if show_message:
            messagebox.showinfo(f"{fmt.upper()} exported", output, parent=self)

    def _export_reviewed_only(self) -> None:
        reviewed = [r for r in self.results
                    if r.get("status") != "OK" or r.get("validation_flags")]
        if not reviewed:
            messagebox.showinfo("No reviewed records",
                                "All scanned records are OK.", parent=self)
            return
        output = self.last_options.get("output") or self.output_var.get().strip() \
            or DEFAULT_OUTPUT
        root, ext = os.path.splitext(output)
        if ext.lower() not in ("." + f for f in OUTPUT_FORMATS):
            ext = "." + self.format_var.get()
        reviewed_path = f"{root}.reviewed{ext}"
        self._export_records(reviewed, path=reviewed_path, show_message=False)
        messagebox.showinfo("Reviewed records exported", reviewed_path,
                            parent=self)

    def _export_txt(self, show_message: bool = True) -> None:
        self._export_records(show_message=show_message)

    def _open_debug_folder(self) -> None:
        folder = os.path.join(_HERE, "omr_debug")
        if os.path.isdir(folder):
            os.startfile(folder)  # type: ignore[attr-defined]
        else:
            messagebox.showinfo("Debug folder", "No debug images have been created yet.",
                                parent=self)

    def _set_running(self, running: bool) -> None:
        self.running = running
        self.start_button.configure(state="disabled" if running else "normal",
                                    text="SCANNING..." if running else "START SCAN")

    def _start_scan(self) -> None:
        if self.running:
            return
        target = self.target_var.get().strip()
        if not target:
            messagebox.showwarning("Input required", "Choose a folder or image first.",
                                   parent=self)
            return
        if not os.path.exists(target):
            messagebox.showerror("Not found", f"Path does not exist:\n{target}",
                                 parent=self)
            return
        try:
            options = {
                "target": target,
                "output": self.output_var.get().strip() or DEFAULT_OUTPUT,
                "template": self.template_var.get().strip(),
                "rules": self.rules_var.get().strip(),
                "ocr": self.ocr_var.get(),
                "fill": float(self.fill_var.get()),
                "partial": float(self.partial_var.get()),
                "dominance": float(self.dominance_var.get()),
                "ink_min": float(self.ink_min_var.get()),
                "debug_dir": os.path.join(_HERE, "omr_debug")
                if self.debug_var.get() else "",
            }
        except ValueError:
            messagebox.showerror("Invalid number",
                                 "Fill / partial / dominance / ink min "
                                 "must be numbers.", parent=self)
            return

        self.last_options = options
        self._clear_results()
        self._set_running(True)
        self.progress.set(0)
        self.progress_label.configure(text="Starting...")
        threading.Thread(target=self._scan_worker, args=(options,),
                         daemon=True).start()

    def _scan_worker(self, options: Dict[str, Any]) -> None:
        def progress(index: int, total: int, name: str) -> None:
            self.msg_queue.put(("progress", index, total, name))

        def on_result(index: int, total: int, result: Dict[str, Any]) -> None:
            name = os.path.basename(result["image"])
            line = backend.summary_line(result, include_flags=False)
            print(f"[LIVE {index}/{total}] {name} -> {result['status']} | {line}",
                  flush=True)
            if result.get("validation_flags"):
                print("    FLAGS: " + "; ".join(result["validation_flags"]),
                      flush=True)
            self.msg_queue.put(("record", index, total, result))

        try:
            results, errors = backend.scan_folder(
                options["target"],
                template=options["template"] or None,
                rules=options["rules"] or None,
                target_size=tuple(backend.TARGET_SIZE),
                fill_threshold=options["fill"],
                partial_threshold=options["partial"],
                partial_dominance=options["dominance"],
                partial_ink_min=options["ink_min"],
                ocr_backend=options["ocr"],
                ocr_gpu=False,
                debug_dir=options["debug_dir"],
                calibration=False,
                progress=progress,
                on_result=on_result)

            print("\n========== FINAL RECORDS ==========", flush=True)
            for result in results:
                print(backend.summary_line(result, include_flags=False),
                      flush=True)
                if result.get("validation_flags"):
                    print("  flags: " + "; ".join(result["validation_flags"]),
                          flush=True)
            ok_count = sum(1 for r in results if r["status"] == "OK")
            print(f"========== SUMMARY: {ok_count}/{len(results)} OK, "
                  f"{len(results) - ok_count} REVIEW_NEEDED, "
                  f"{len(errors)} error(s) ==========", flush=True)
            print(f"[OUTPUT] {options['output']}", flush=True)
            self.msg_queue.put(("done", results, errors))
        except Exception:
            self.msg_queue.put(("error", traceback.format_exc()))

    def _drain_queue(self) -> None:
        while True:
            try:
                msg = self.msg_queue.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == "progress":
                _, index, total, name = msg
                self.progress.set(index / max(total, 1))
                self.progress_label.configure(text=f"{index}/{total}: {name}")
            elif kind == "record":
                _, index, total, result = msg
                self.results.append(result)
                rebuilt = False
                # If no template-defined columns, learn columns from first result.
                if not self._columns_from_template and len(self.results) == 1:
                    old_cols = list(self.output_columns)
                    self._sync_columns_from_results(self.results)
                    rebuilt = list(self.output_columns) != old_cols
                if not rebuilt:
                    self._insert_result_row(result)
                self.progress_label.configure(text=f"{index}/{total}: scanned")
            elif kind == "done":
                _, results, errors = msg
                self._show_results(results)
                self._set_running(False)
                self.progress.set(1)
                ok = sum(1 for r in results if r["status"] == "OK")
                self.progress_label.configure(
                    text=f"Done: {ok}/{len(results)} OK")
                self._export_records(show_message=False)
                if errors:
                    messagebox.showwarning(
                        "Some sheets failed", "\n".join(errors[:8]), parent=self)
            elif kind == "error":
                self._set_running(False)
                messagebox.showerror("Scan failed", msg[1][:2000], parent=self)
        self.after(120, self._drain_queue)

    def _insert_result_row(self, result: Dict[str, Any]) -> None:
        cells = self._result_cells(result)
        values = [cells.get(col, "") for col in self.result_tree["columns"]]
        self.result_tree.insert("", "end", values=values)
        self.after_idle(lambda: _autosize_tree_columns(self.result_tree))

    def _show_results(self, results: List[Dict[str, Any]]) -> None:
        self.results = list(results)
        self._sync_columns_from_results(self.results)
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)
        for result in results:
            self._insert_result_row(result)
        self.after_idle(lambda: _autosize_tree_columns(self.result_tree))

    def _clear_results(self) -> None:
        self.results = []
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)
        self.progress.set(0)
        self.progress_label.configure(text="Ready")

    def _on_tree_mousewheel(self, event: tk.Event) -> str:
        """Scroll the results list with the mouse wheel."""
        if getattr(event, "num", None) == 4:
            step = -1
        elif getattr(event, "num", None) == 5:
            step = 1
        else:
            step = -1 if getattr(event, "delta", 0) > 0 else 1
        self.result_tree.yview_scroll(step, "units")
        return "break"

    def _show_selected_detail(self) -> None:
        selected = self.result_tree.selection()
        if not selected:
            messagebox.showinfo("No selection",
                                "Select a result row first.", parent=self)
            return
        index = self.result_tree.index(selected[0])
        if 0 <= index < len(self.results):
            result = self.results[index]
            DetailDialog(self, os.path.basename(result["image"]), result)

    # ------------------------------------------------------------------
    # Template Designer tab
    # ------------------------------------------------------------------
    def _build_template_tab(self) -> None:
        parent = self.template_tab
        top = ctk.CTkFrame(parent, fg_color="transparent")
        top.pack(fill="x", padx=12, pady=(12, 6))
        ctk.CTkButton(top, text="Load sheet image", width=150,
                      command=self._load_sheet_image).pack(side="left")
        self.tpl_image_label = ctk.CTkLabel(
            top, text="No image loaded (sheets are aligned to 1000x2400)",
            anchor="w", text_color="gray70")
        self.tpl_image_label.pack(side="left", padx=14)

        tools = ctk.CTkFrame(parent, fg_color="transparent")
        tools.pack(fill="x", padx=12, pady=4)
        self.tool_var = tk.StringVar(value="OMR Grid")
        ctk.CTkLabel(tools, text="Draw:").pack(side="left")
        seg = ctk.CTkSegmentedButton(
            tools, values=list(TOOL_TO_KIND), variable=self.tool_var,
            command=self._on_tool_change)
        seg.pack(side="left", padx=10)
        ctk.CTkLabel(tools, text="Template tools:", text_color="gray70").pack(
            side="left", padx=(22, 4))
        ctk.CTkButton(tools, text="New template", width=110,
                      command=self._new_template).pack(side="left", padx=3)
        ctk.CTkButton(tools, text="Auto-generate", width=115,
                      command=self._auto_generate_template).pack(
            side="left", padx=3)
        ctk.CTkButton(tools, text="Load template", width=110,
                      command=self._load_template).pack(side="left", padx=3)
        ctk.CTkButton(tools, text="Save", width=70,
                      command=self._save_template).pack(side="left", padx=3)
        ctk.CTkButton(tools, text="Save As...", width=90,
                      command=lambda: self._save_template(save_as=True)).pack(
            side="left", padx=3)
        self.multi_allowed_var = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(tools, text="Default: allow multiple",
                        variable=self.multi_allowed_var).pack(
            side="left", padx=(18, 4))

        fields = ctk.CTkFrame(parent)
        fields.pack(fill="x", padx=12, pady=6)
        self.tpl_name_var = tk.StringVar(value="Subject Code")
        self.tpl_cols_var = tk.StringVar(value="6")
        self.tpl_rows_var = tk.StringVar(value="10")
        self.tpl_allowed_var = tk.StringVar(value="all")
        self.tpl_multi_var = tk.StringVar(value="default")
        for label, var, width in (
            ("Field name", self.tpl_name_var, 200),
            ("Columns", self.tpl_cols_var, 70),
            ("Rows", self.tpl_rows_var, 70),
            ("Allowed digits", self.tpl_allowed_var, 130),
            ("Allow multiple", self.tpl_multi_var, 130),
        ):
            ctk.CTkLabel(fields, text=label).pack(side="left", padx=(10, 4))
            ctk.CTkEntry(fields, textvariable=var, width=width).pack(side="left")

        body = ctk.CTkFrame(parent, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=12, pady=6)

        canvas_frame = ctk.CTkFrame(body, width=CANVAS_W + 12)
        canvas_frame.pack(side="left", fill="y")

        zoom_bar = ctk.CTkFrame(canvas_frame, fg_color="transparent")
        zoom_bar.pack(fill="x", padx=6, pady=(6, 2))
        ctk.CTkLabel(zoom_bar, text="Zoom", width=42).pack(side="left")
        ctk.CTkButton(zoom_bar, text="-", width=28,
                      command=lambda: self._zoom_by(1 / 1.2)).pack(side="left", padx=2)
        self.zoom_label = ctk.CTkLabel(zoom_bar, text="100%", width=52)
        self.zoom_label.pack(side="left", padx=2)
        ctk.CTkButton(zoom_bar, text="+", width=28,
                      command=lambda: self._zoom_by(1.2)).pack(side="left", padx=2)
        ctk.CTkButton(zoom_bar, text="Fit", width=42,
                      command=self._zoom_fit).pack(side="left", padx=2)

        holder = tk.Frame(canvas_frame, bg="#1a1a1a")
        holder.pack(fill="both", expand=True, padx=6, pady=6)
        self.canvas = tk.Canvas(holder, width=CANVAS_W - 18,
                                height=CANVAS_H - 18, bg="#1a1a1a",
                                highlightthickness=0)
        self.vsb = tk.Scrollbar(holder, orient="vertical",
                                command=self.canvas.yview)
        self.hsb = tk.Scrollbar(holder, orient="horizontal",
                                command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=self.vsb.set,
                              xscrollcommand=self.hsb.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vsb.grid(row=0, column=1, sticky="ns")
        self.hsb.grid(row=1, column=0, sticky="ew")
        holder.grid_rowconfigure(0, weight=1)
        holder.grid_columnconfigure(0, weight=1)

        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<ButtonPress-2>", self._on_pan_press)
        self.canvas.bind("<B2-Motion>", self._on_pan_move)
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind("<Button-4>", lambda e: self._zoom_by(1.2))
        self.canvas.bind("<Button-5>", lambda e: self._zoom_by(1 / 1.2))
        ctk.CTkLabel(canvas_frame,
                     text="Wheel = zoom  |  Middle-drag / scrollbars = pan",
                     text_color="gray70", anchor="w").pack(fill="x", padx=8, pady=(0, 6))

        right = ctk.CTkFrame(body)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        right.grid_rowconfigure(1, weight=1)
        right.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(right, text="Drawn regions", anchor="w").grid(
            row=0, column=0, sticky="ew", padx=10, pady=(8, 4))
        self.region_tree = ttk.Treeview(
            right, columns=("name", "kind", "rect", "cols", "rows", "digits",
                            "multi"),
            show="headings", height=14)
        for col, text, width in (
            ("name", "Field name", 180), ("kind", "Kind", 80),
            ("rect", "x1,y1,x2,y2", 170), ("cols", "Cols", 55),
            ("rows", "Rows", 55), ("digits", "Allowed", 90),
            ("multi", "Allow multiple", 110),
        ):
            self.region_tree.heading(col, text=text)
            self.region_tree.column(col, width=width, anchor="w")
        _style_treeview(self.region_tree)
        self.region_tree.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)

        btns = ctk.CTkFrame(right, fg_color="transparent")
        btns.grid(row=2, column=0, sticky="ew", padx=8, pady=(8, 2))
        ctk.CTkButton(btns, text="Edit selected", width=115,
                      command=self._edit_region).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="Delete selected", width=120,
                      command=self._delete_region).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="Clear all", width=100,
                      command=self._clear_regions).pack(side="left", padx=4)
        ctk.CTkLabel(right, text="Drag = add  |  Double-click row = edit",
                     text_color="gray70", anchor="w").grid(
            row=3, column=0, sticky="ew", padx=12, pady=(0, 8))
        self.region_tree.bind("<Double-1>", lambda _e: self._edit_region())
        self.region_tree.bind("<Delete>", lambda _e: self._delete_region())

    def _on_tool_change(self, value: str) -> None:
        kind = TOOL_TO_KIND.get(value, "grid")
        defaults = {"grid": "New Field", "mcq": "MCQ Answers",
                    "printed": "Serial No. (Top Left Printed)",
                    "barcode": "Barcode"}
        self.tpl_name_var.set(defaults[kind])
        self.tpl_cols_var.set("10" if kind == "mcq" else ("6" if kind == "grid" else "0"))
        self.tpl_rows_var.set("4" if kind == "mcq" else "10")
        self.tpl_allowed_var.set("all")

    def _infer_cols_for_name(self, name: str, fallback: int) -> int:
        key = backend._key_from_name(name)
        expected = {
            "answer_book_code": 6,
            "subject_code": 6,
            "marks_examiner": 3,
            "marks_checking_asst": 3,
            "examiner_id": 5,
        }
        return expected.get(key, fallback) if key else fallback

    def _load_sheet_image(self, path: Optional[str] = None) -> None:
        if not path:
            path = filedialog.askopenfilename(
                parent=self, title="Select one OMR sheet",
                filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All", "*.*")])
        if not path:
            return
        image = cv2.imread(path)
        if image is None:
            messagebox.showerror("Image error", f"Cannot read:\n{path}", parent=self)
            return
        try:
            warped, info = backend.align_sheet(image, tuple(backend.TARGET_SIZE))
        except Exception as exc:
            messagebox.showerror("Alignment failed", str(exc), parent=self)
            return
        # Sheets without the original fiducial marks cannot be aligned to the
        # fixed 1000x2400 canvas without distorting the photo.  Keep the
        # original pixels in that case so the designer shows the sheet as-is
        # (regions are scaled back to the scan canvas automatically).
        if int(info.get("fiducials_used", 0)) < 4 or "fallback" in str(
                info.get("method", "")).lower():
            warped = image
            note = "original (no fiducial alignment)"
        else:
            note = f"aligned {warped.shape[1]}x{warped.shape[0]}"
        self.warped = warped
        self.image_name = os.path.basename(path)
        self.image_path = path
        self.regions = []
        self.temp_rect = None
        self.zoom = 1.0
        self.tpl_image_label.configure(
            text=f"{self.image_name}  ->  {note}")
        self._refresh_region_list()
        self._draw_canvas()

    # ---- zoom / pan ------------------------------------------------------
    def _zoom_by(self, factor: float) -> None:
        if self.warped is None:
            return
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        view_w = canvas_w if canvas_w > 50 else (CANVAS_W - 18)
        view_h = canvas_h if canvas_h > 50 else (CANVAS_H - 18)
        centre_x = self.canvas.canvasx(view_w / 2)
        centre_y = self.canvas.canvasy(view_h / 2)
        self._zoom_at(centre_x / self.tpl_sx, centre_y / self.tpl_sy,
                      factor, view_w / 2, view_h / 2)

    def _zoom_at(self, warped_x: float, warped_y: float, factor: float,
                 widget_x: float, widget_y: float) -> None:
        new_zoom = min(max(self.zoom * factor, 0.12), 3.0)
        if abs(new_zoom - self.zoom) < 1e-6:
            return
        self.zoom = new_zoom
        self._draw_canvas()
        self._scroll_to_warped(warped_x, warped_y, widget_x, widget_y)

    def _scroll_to_warped(self, warped_x: float, warped_y: float,
                          widget_x: float, widget_y: float) -> None:
        left = warped_x * self.tpl_sx - widget_x
        top = warped_y * self.tpl_sy - widget_y
        self.canvas.xview_moveto(min(max(left / self.tpl_img_w, 0.0), 1.0))
        self.canvas.yview_moveto(min(max(top / self.tpl_img_h, 0.0), 1.0))

    def _zoom_fit(self) -> None:
        self.zoom = 1.0
        self._draw_canvas()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def _on_mousewheel(self, event: Any) -> None:
        if self.warped is None:
            return
        factor = 1.2 if event.delta > 0 else 1 / 1.2
        warped_x = self.canvas.canvasx(event.x) / self.tpl_sx
        warped_y = self.canvas.canvasy(event.y) / self.tpl_sy
        self._zoom_at(warped_x, warped_y, factor, event.x, event.y)

    def _on_pan_press(self, event: Any) -> None:
        self.canvas.scan_mark(event.x, event.y)

    def _on_pan_move(self, event: Any) -> None:
        self.canvas.scan_dragto(event.x, event.y, gain=1)

    # ---- canvas drawing --------------------------------------------------
    def _draw_canvas(self) -> None:
        self.canvas.delete("all")
        if self.warped is None:
            self.canvas.create_text(CANVAS_W // 3, CANVAS_H // 3,
                                    text="Load a sheet image to begin",
                                    fill="gray60", font=("Arial", 14))
            self.canvas.configure(scrollregion=(0, 0, CANVAS_W, CANVAS_H))
            self.zoom_label.configure(text="100%")
            return
        warped_h, warped_w = self.warped.shape[:2]
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        view_w = canvas_w if canvas_w > 50 else (CANVAS_W - 18)
        view_h = canvas_h if canvas_h > 50 else (CANVAS_H - 18)
        fit = min((view_w - 10) / float(warped_w), (view_h - 10) / float(warped_h))
        self.tpl_sx = fit * self.zoom
        self.tpl_sy = fit * self.zoom
        self.tpl_img_w = max(1, int(round(warped_w * self.tpl_sx)))
        self.tpl_img_h = max(1, int(round(warped_h * self.tpl_sy)))
        rgb = cv2.cvtColor(self.warped, cv2.COLOR_BGR2RGB)
        resample = Image.Resampling.BILINEAR if self.zoom > 1.4 \
            else Image.Resampling.LANCZOS
        pil = Image.fromarray(rgb).resize((self.tpl_img_w, self.tpl_img_h),
                                          resample)
        self.tpl_photo = ImageTk.PhotoImage(pil)
        self.canvas.create_image(0, 0, anchor="nw", image=self.tpl_photo)
        self.canvas.configure(scrollregion=(0, 0, self.tpl_img_w, self.tpl_img_h))
        selected = {self.region_tree.index(item)
                    for item in self.region_tree.selection()}
        for index, region in enumerate(self.regions):
            self._draw_rect(region["rect"], KIND_COLORS[region["kind"]],
                            label=region["name"], cols=region.get("cols", 0),
                            width=3 if index in selected else 2)
        self.temp_item = None
        if self.temp_rect:
            self._update_temp_rect()
        self.zoom_label.configure(text=f"{int(round(self.zoom * 100))}%")

    def _update_temp_rect(self) -> None:
        if self.temp_item is not None:
            self.canvas.delete(self.temp_item)
            self.temp_item = None
        if not self.temp_rect:
            return
        x1, y1, x2, y2 = self.temp_rect
        self.temp_item = self.canvas.create_rectangle(
            x1 * self.tpl_sx, y1 * self.tpl_sy, x2 * self.tpl_sx,
            y2 * self.tpl_sy, outline="#ffffff", width=2, dash=(4, 3))

    def _draw_rect(self, rect: Tuple[int, int, int, int], color: str,
                   label: str = "", dashed: bool = False, cols: int = 0,
                   width: int = 2) -> None:
        x1, y1, x2, y2 = rect
        cx1 = x1 * self.tpl_sx
        cy1 = y1 * self.tpl_sy
        cx2 = x2 * self.tpl_sx
        cy2 = y2 * self.tpl_sy
        options: Dict[str, Any] = {"outline": color, "width": width}
        if dashed:
            options["dash"] = (4, 3)
        self.canvas.create_rectangle(cx1, cy1, cx2, cy2, **options)
        if cols > 1:
            step = (cx2 - cx1) / float(cols)
            for c in range(1, cols):
                gx = cx1 + c * step
                self.canvas.create_line(gx, cy1, gx, cy2, fill=color, dash=(2, 2))
        if label:
            self.canvas.create_text(cx1 + 4, max(4, cy1 - 9), text=label,
                                    fill=color, anchor="w", font=("Arial", 9))

    def _canvas_to_warped(self, cx: float, cy: float) -> Tuple[int, int]:
        canvas_x = self.canvas.canvasx(cx)
        canvas_y = self.canvas.canvasy(cy)
        return (int(round(canvas_x / self.tpl_sx)),
                int(round(canvas_y / self.tpl_sy)))

    def _on_canvas_press(self, event: Any) -> None:
        if self.warped is None:
            return
        self.drag_start = (event.x, event.y)

    def _on_canvas_drag(self, event: Any) -> None:
        if self.drag_start is None or self.warped is None:
            return
        x1, y1 = self._canvas_to_warped(*self.drag_start)
        x2, y2 = self._canvas_to_warped(event.x, event.y)
        self.temp_rect = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        self._update_temp_rect()

    def _on_canvas_release(self, event: Any) -> None:
        if self.drag_start is None or self.warped is None:
            return
        x1, y1 = self._canvas_to_warped(*self.drag_start)
        x2, y2 = self._canvas_to_warped(event.x, event.y)
        self.drag_start = None
        self.temp_rect = None
        rect = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        if rect[2] - rect[0] < 8 or rect[3] - rect[1] < 8:
            # A click (not a drag) selects the region under the cursor so the
            # Edit / Delete buttons act on it immediately.
            index = self._region_index_at(x2, y2)
            if index is not None:
                self._select_region_row(index)
            self._draw_canvas()
            return
        kind = TOOL_TO_KIND.get(self.tool_var.get(), "grid")
        name = self.tpl_name_var.get().strip() or "New Field"
        try:
            cols = max(0, int(self.tpl_cols_var.get()))
            rows = max(1, int(self.tpl_rows_var.get()))
        except ValueError:
            cols, rows = 0, 10
        if kind == "grid":
            cols = self._infer_cols_for_name(name, cols)
        try:
            multi = self._parse_multi_text(self.tpl_multi_var.get())
        except ValueError as exc:
            messagebox.showerror("Invalid 'Allow multiple'", str(exc), parent=self)
            return
        self.regions.append({
            "name": name, "kind": kind, "rect": list(rect),
            "cols": cols, "rows": rows,
            "allowed": self.tpl_allowed_var.get().strip() or "all",
            "multi": multi,
        })
        self._refresh_region_list()
        self._select_region_row(len(self.regions) - 1)
        self._draw_canvas()

    def _region_index_at(self, x: int, y: int) -> Optional[int]:
        """Return the index of the topmost region containing (x, y)."""
        for index in range(len(self.regions) - 1, -1, -1):
            x1, y1, x2, y2 = self.regions[index]["rect"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                return index
        return None

    def _select_region_row(self, index: int) -> None:
        """Select a region in the tree so Edit / Delete operate on it."""
        children = self.region_tree.get_children()
        if not children:
            return
        index = max(0, min(index, len(children) - 1))
        item = children[index]
        self.region_tree.selection_set(item)
        self.region_tree.focus(item)
        self.region_tree.see(item)

    def _refresh_region_list(self) -> None:
        for item in self.region_tree.get_children():
            self.region_tree.delete(item)
        for region in self.regions:
            self.region_tree.insert("", "end", values=(
                region["name"], region["kind"],
                ",".join(str(v) for v in region["rect"]),
                region["cols"], region["rows"], region["allowed"],
                region.get("multi", "default")))

    def _delete_region(self) -> None:
        selected = self.region_tree.selection()
        if not selected:
            messagebox.showinfo("No selection",
                                "Select a region row (or click a drawn region) "
                                "to delete.", parent=self)
            return
        # Delete from the highest index down so earlier deletions do not shift
        # the indices of the rows still waiting to be removed.
        indices = sorted({self.region_tree.index(item) for item in selected},
                         reverse=True)
        for index in indices:
            if 0 <= index < len(self.regions):
                del self.regions[index]
        self._refresh_region_list()
        if self.regions:
            self._select_region_row(min(indices[-1], len(self.regions) - 1))
        self._draw_canvas()

    def _clear_regions(self) -> None:
        self.regions = []
        self._refresh_region_list()
        self._draw_canvas()

    def _edit_region(self) -> None:
        selected = self.region_tree.selection()
        if not selected:
            messagebox.showinfo("No selection",
                                "Select a region row to edit.", parent=self)
            return
        index = self.region_tree.index(selected[0])
        if not 0 <= index < len(self.regions):
            return
        region = self.regions[index]
        x1, y1, x2, y2 = region["rect"]
        specs = [
            ("name", "Field name", "text", region["name"], None),
            ("kind", "Kind (grid/mcq/printed/barcode)", "combo", region["kind"],
             ("grid", "mcq", "printed", "barcode")),
            ("x1", "x1", "text", x1, None),
            ("y1", "y1", "text", y1, None),
            ("x2", "x2", "text", x2, None),
            ("y2", "y2", "text", y2, None),
            ("cols", "Columns", "text", region["cols"], None),
            ("rows", "Rows", "text", region["rows"], None),
            ("allowed", "Allowed digits", "text", region["allowed"], None),
            ("multi", "Allow multiple (yes/no or 1,0,...)", "text",
             region.get("multi", "default"), None),
        ]
        dialog = FormDialog(self, "Edit region", specs)
        self.wait_window(dialog)
        if not dialog.result:
            return
        values = dialog.result
        try:
            rect = [int(values[k]) for k in ("x1", "y1", "x2", "y2")]
            if rect[2] <= rect[0] or rect[3] <= rect[1]:
                raise ValueError("x2/y2 must be greater than x1/y1")
            cols = max(0, int(values["cols"]))
            rows = max(1, int(values["rows"]))
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc), parent=self)
            return
        name = str(values["name"]).strip() or "New Field"
        if values["kind"] == "grid":
            cols = self._infer_cols_for_name(name, cols)
        try:
            multi = self._parse_multi_text(values["multi"])
        except ValueError as exc:
            messagebox.showerror("Invalid 'Allow multiple'", str(exc), parent=self)
            return
        self.regions[index] = {
            "name": name,
            "kind": values["kind"],
            "rect": rect,
            "cols": cols,
            "rows": rows,
            "allowed": str(values["allowed"]).strip() or "all",
            "multi": multi,
        }
        self._refresh_region_list()
        self._select_region_row(index)
        self._draw_canvas()

    def _new_template(self) -> None:
        """Reset the designer so a fresh template can be drawn."""
        if self.regions and not messagebox.askyesno(
                "New template",
                "Discard the current regions and start a new template?",
                parent=self):
            return
        self.warped = None
        self.image_name = ""
        self.image_path = None
        self.regions = []
        self.temp_rect = None
        self.drag_start = None
        self.zoom = 1.0
        self.current_template_path = None
        self.tpl_name_var.set("Subject Code")
        self.tpl_cols_var.set("6")
        self.tpl_rows_var.set("10")
        self.tpl_allowed_var.set("all")
        self.tpl_multi_var.set("default")
        self.tpl_image_label.configure(
            text="No image loaded (sheets are aligned to 1000x2400)")
        self._refresh_region_list()
        self._draw_canvas()

    def _save_template(self, save_as: bool = False) -> None:
        if not self.regions:
            messagebox.showwarning("Nothing to save",
                                   "Draw at least one region first.", parent=self)
            return
        unknown = [r["name"] for r in self.regions
                   if r["kind"] != "barcode"
                   and not backend._key_from_name(r["name"])]
        if unknown:
            messagebox.showerror(
                "Unrecognised field name",
                "These names are not mapped by the scanner:\n  " +
                "\n  ".join(unknown) +
                "\n\nUse names containing: serial / answer book / subject / "
                "marks examiner / marks asst / examiner ID", parent=self)
            return
        if self.warped is None:
            messagebox.showwarning("No image", "Load a sheet image first.",
                                   parent=self)
            return
        if save_as or not self.current_template_path:
            path = filedialog.asksaveasfilename(
                parent=self,
                title="Save template as JSON",
                defaultextension=".json",
                initialfile=os.path.basename(self.current_template_path or
                                             "omr_template.json"),
                filetypes=[("JSON", "*.json"), ("All", "*.*")])
            if not path:
                return
            self.current_template_path = path
        else:
            path = self.current_template_path
        fields: List[Dict[str, Any]] = []
        barcode_roi = None
        h, w = self.warped.shape[:2]
        for region in self.regions:
            x1, y1, x2, y2 = region["rect"]
            roi = [int(x1), int(y1), int(x2), int(y2)]
            if region["kind"] == "barcode":
                barcode_roi = roi
                continue
            try:
                multi_value = self._multi_to_json(region.get("multi", "default"))
            except ValueError as exc:
                messagebox.showerror(
                    "Invalid 'Allow multiple'",
                    f"{region['name']}: {exc}", parent=self)
                return
            grid_kind = region["kind"] in ("grid", "mcq")
            field = {
                "name": region["name"],
                "kind": "grid" if grid_kind else "printed",
                "omr_roi": roi if grid_kind else None,
                "hw_roi": roi if region["kind"] == "printed" else None,
                "cols": region["cols"] if grid_kind else 0,
                "rows": region["rows"],
                "valid_digits": region["allowed"],
            }
            if multi_value is not None:
                field["multiple_bubbles_allowed"] = multi_value
            fields.append(field)
        template = {
            "template_name": "GUI template",
            "canvas": [int(w), int(h)],
            "source_image": self.image_name,
            "created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "multiple_bubbles_allowed": bool(self.multi_allowed_var.get()),
            "barcode_roi": barcode_roi,
            "fields": fields,
        }
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(template, fh, indent=2)
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc), parent=self)
            return
        self.template_var.set(path)
        messagebox.showinfo("Template saved",
                            f"{path}\n\nIt is now selected in the Scan tab.",
                            parent=self)

    def _load_template_from_dict(self, template: Dict[str, Any],
                                 path: Optional[str] = None,
                                 show_message: bool = True) -> None:
        if path:
            self.current_template_path = path
        self.multi_allowed_var.set(backend.template_allows_multiple(template))
        if self.warped is None:
            source = template.get("source_image")
            candidate = os.path.join(os.path.dirname(path or ""), source or "")
            if source and os.path.exists(candidate):
                self._load_sheet_image(candidate)
            elif path:
                messagebox.showinfo(
                    "No preview image",
                    "No sample sheet found next to the template. Regions are "
                    "loaded into the table and can still be edited.", parent=self)
        canvas_size = template.get("canvas") or [1000, 2400]
        sw, sh = canvas_size[:2]
        target_w = self.warped.shape[1] if self.warped is not None else int(sw)
        target_h = self.warped.shape[0] if self.warped is not None else int(sh)
        sx = target_w / float(sw)
        sy = target_h / float(sh)

        def to_corners(roi: Sequence[int]) -> List[int]:
            x1, y1, x2, y2 = [float(v) for v in roi]
            return [int(round(x1 * sx)), int(round(y1 * sy)),
                    int(round(x2 * sx)), int(round(y2 * sy))]

        self.regions = []
        for field in template.get("fields", []):
            name = field.get("name", "")
            kind = "grid" if field.get("omr_roi") else "printed"
            roi = field.get("omr_roi") or field.get("hw_roi")
            if not roi:
                continue
            digits = field.get("valid_digits")
            if isinstance(digits, list):
                allowed = ",".join(str(d) for d in digits)
            else:
                allowed = str(digits or "all")
            raw_cols = int(field.get("cols", 0) or 0)
            cols = self._infer_cols_for_name(name, raw_cols) if kind == "grid" else 0
            multi = field.get("multiple_bubbles_allowed")
            if multi is None:
                multi = field.get("allow_multiple_bubbles")
            self.regions.append({
                "name": name, "kind": kind, "rect": to_corners(roi),
                "cols": cols,
                "rows": int(field.get("rows", 10) or 10),
                "allowed": allowed,
                "multi": self._multi_to_text(multi),
            })
        barcode = template.get("barcode_roi")
        if barcode:
            self.regions.append({
                "name": "Barcode", "kind": "barcode",
                "rect": to_corners(barcode), "cols": 0, "rows": 10,
                "allowed": "all", "multi": "default",
            })
        self._refresh_region_list()
        self._draw_canvas()
        if path:
            self.template_var.set(path)
        if show_message:
            messagebox.showinfo("Template loaded",
                                f"{len(self.regions)} region(s) loaded.",
                                parent=self)

    def _auto_generate_template(self) -> None:
        """Auto-detect regions from the loaded sheet image."""
        if self.warped is None or not self.image_path:
            path = filedialog.askopenfilename(
                parent=self, title="Select a sheet image to auto-generate template",
                filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All", "*.*")])
            if not path:
                return
            self._load_sheet_image(path)
        if not self.image_path:
            return
        try:
            import auto_omr_template_generator as genmod
            generator = genmod.AutoOMRTemplateGenerator()
            warped, _thresh = generator.load_and_normalize(self.image_path)
            fd, out_path = tempfile.mkstemp(prefix="omr_auto_", suffix=".json")
            os.close(fd)
            try:
                template = generator.generate_template(
                    image_path=self.image_path,
                    output_json_path=out_path)
            finally:
                try:
                    os.remove(out_path)
                except OSError:
                    pass
        except Exception as exc:
            messagebox.showerror("Auto-generate failed", str(exc), parent=self)
            return
        if not template.get("fields"):
            messagebox.showwarning(
                "No regions detected",
                "The auto-generator could not detect any template regions in "
                "this image. You can still draw regions manually.", parent=self)
            return
        # Use the generator's canonical warped image so ROIs align exactly.
        self.warped = warped
        self.image_name = os.path.basename(self.image_path)
        self.tpl_image_label.configure(
            text=f"{self.image_name}  ->  auto-warped "
                 f"{warped.shape[1]}x{warped.shape[0]}")
        self.zoom = 1.0
        self._load_template_from_dict(template, path=None, show_message=False)
        self.current_template_path = None
        messagebox.showinfo(
            "Template auto-generated",
            f"{len(self.regions)} region(s) detected.\n\n"
            "Review the regions, adjust if needed, then use Save As...",
            parent=self)

    def _load_template(self) -> None:
        path = filedialog.askopenfilename(
            parent=self, title="Load template JSON",
            filetypes=[("JSON", "*.json"), ("All", "*.*")])
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                template = json.load(fh)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Load failed", str(exc), parent=self)
            return
        self._load_template_from_dict(template, path=path, show_message=True)

    # ------------------------------------------------------------------
    # Validation & Conditions tab
    # ------------------------------------------------------------------
    def _build_rules_tab(self) -> None:
        parent = self.rules_tab
        header = ctk.CTkFrame(parent, fg_color="transparent")
        header.pack(fill="x", padx=12, pady=(12, 4))
        ctk.CTkLabel(header, text="Validation & Conditions",
                     font=ctk.CTkFont(size=17, weight="bold")).pack(side="left")
        ctk.CTkButton(header, text="Load rules JSON", width=150,
                      command=self._load_rules_file).pack(side="right", padx=4)
        ctk.CTkButton(header, text="Save rules JSON", width=150,
                      command=self._save_rules_file).pack(side="right", padx=4)

        scroll = ctk.CTkScrollableFrame(parent, label_text="")
        scroll.pack(fill="both", expand=True, padx=12, pady=6)

        # ---- Field rules -------------------------------------------------
        f1 = ctk.CTkFrame(scroll)
        f1.pack(fill="x", padx=6, pady=8)
        ctk.CTkLabel(f1, text="1. Field rules",
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=6)
        self.rule_tree = ttk.Treeview(
            f1, columns=("field", "label", "enabled", "required", "expected",
                         "allowed", "min_len", "max_len", "min_val", "max_val"),
            show="headings", height=6)
        for col, text, width in (
            ("field", "Field", 150), ("label", "Label", 110),
            ("enabled", "On", 45), ("required", "Required", 70),
            ("expected", "Expected", 90), ("allowed", "Allowed", 120),
            ("min_len", "Min len", 65), ("max_len", "Max len", 65),
            ("min_val", "Min", 55), ("max_val", "Max", 55),
        ):
            self.rule_tree.heading(col, text=text)
            self.rule_tree.column(col, width=width, anchor="w")
        _style_treeview(self.rule_tree)
        self.rule_tree.pack(fill="x", padx=8, pady=4)
        b1 = ctk.CTkFrame(f1, fg_color="transparent")
        b1.pack(fill="x", padx=8, pady=(2, 8))
        ctk.CTkButton(b1, text="Add rule", width=110,
                      command=self._add_rule).pack(side="left", padx=4)
        ctk.CTkButton(b1, text="Edit rule", width=110,
                      command=self._edit_rule).pack(side="left", padx=4)
        ctk.CTkButton(b1, text="Delete rule", width=110,
                      command=self._delete_rule).pack(side="left", padx=4)

        # ---- Conditions --------------------------------------------------
        f2 = ctk.CTkFrame(scroll)
        f2.pack(fill="x", padx=6, pady=8)
        ctk.CTkLabel(f2, text="2. Cross-field conditions",
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=6)
        self.cond_tree = ttk.Treeview(
            f2, columns=("enabled", "if_field", "if_op", "if_value",
                         "then_field", "then_op", "then_value", "message"),
            show="headings", height=6)
        for col, text, width in (
            ("enabled", "On", 45), ("if_field", "IF field", 140),
            ("if_op", "IF op", 100), ("if_value", "IF value", 100),
            ("then_field", "THEN field", 140), ("then_op", "THEN op", 100),
            ("then_value", "THEN value", 110), ("message", "Message", 260),
        ):
            self.cond_tree.heading(col, text=text)
            self.cond_tree.column(col, width=width, anchor="w")
        _style_treeview(self.cond_tree)
        self.cond_tree.pack(fill="x", padx=8, pady=4)
        b2 = ctk.CTkFrame(f2, fg_color="transparent")
        b2.pack(fill="x", padx=8, pady=(2, 8))
        ctk.CTkButton(b2, text="Add condition", width=130,
                      command=self._add_condition).pack(side="left", padx=4)
        ctk.CTkButton(b2, text="Edit condition", width=130,
                      command=self._edit_condition).pack(side="left", padx=4)
        ctk.CTkButton(b2, text="Delete condition", width=130,
                      command=self._delete_condition).pack(side="left", padx=4)

        # ---- Row flags ---------------------------------------------------
        f3 = ctk.CTkFrame(scroll)
        f3.pack(fill="x", padx=6, pady=8)
        ctk.CTkLabel(f3, text="3. Row-level flags",
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=6)
        self.row_vars: Dict[str, tk.BooleanVar] = {}
        self.conf_var = tk.StringVar(value="0.80")
        for key, label in ROW_FLAG_SPECS:
            ctk.CTkCheckBox(f3, text=label,
                            variable=self._row_var(key)).pack(anchor="w", padx=14, pady=3)
        conf_row = ctk.CTkFrame(f3, fg_color="transparent")
        conf_row.pack(fill="x", padx=14, pady=4)
        ctk.CTkLabel(conf_row, text="Minimum serial OCR confidence:").pack(side="left")
        ctk.CTkEntry(conf_row, textvariable=self.conf_var, width=80).pack(
            side="left", padx=8)

    def _row_var(self, key: str) -> tk.BooleanVar:
        if key not in self.row_vars:
            self.row_vars[key] = tk.BooleanVar(value=False)
        return self.row_vars[key]

    # ---- rule table helpers --------------------------------------------
    def _refresh_rules_tables(self) -> None:
        for item in self.rule_tree.get_children():
            self.rule_tree.delete(item)
        for rule in self.rules_data.get("field_rules", []):
            self.rule_tree.insert("", "end", values=(
                rule.get("field", ""), rule.get("label", ""),
                "yes" if rule.get("enabled", True) else "no",
                "yes" if rule.get("required") else "no",
                rule.get("expected", ""), rule.get("allowed", ""),
                rule.get("min_length", ""), rule.get("max_length", ""),
                rule.get("min_value", ""), rule.get("max_value", "")))
        for item in self.cond_tree.get_children():
            self.cond_tree.delete(item)
        for cond in self.rules_data.get("conditions", []):
            self.cond_tree.insert("", "end", values=(
                "yes" if cond.get("enabled", True) else "no",
                cond.get("if_field", ""), cond.get("if_op", ""),
                cond.get("if_value", ""), cond.get("then_field", ""),
                cond.get("then_op", ""), cond.get("then_value", ""),
                cond.get("message", "")))

    def _field_options(self) -> Tuple[str, ...]:
        """Return template field keys plus standard columns for rule/condition combos."""
        if self.fields:
            opts = list(self.fields)
            for extra in ("barcode", "serial"):
                if extra not in opts:
                    opts.append(extra)
            return tuple(opts)
        # Fall back to current output columns (template-derived when available).
        opts = [c for c in self.output_columns if c not in ("file", "status", "flags", "answers")]
        return tuple(opts) if opts else tuple(list(OUTPUT_COLUMNS))

    def _field_specs(self, base_specs: List[Tuple], field_keys: Tuple[str, ...]) -> List[Tuple]:
        """Replace None options in field combo specs with dynamic field keys."""
        out = []
        for key, label, kind, default, options in base_specs:
            if options is None and kind == "combo" and key in ("field", "if_field", "then_field"):
                out.append((key, label, kind, default, field_keys))
            else:
                out.append((key, label, kind, default, options))
        return out

    def _add_rule(self) -> None:
        specs = self._field_specs(FIELD_RULE_SPECS, self._field_options())
        dialog = FormDialog(self, "Add field rule", specs)
        self.wait_window(dialog)
        if dialog.result:
            self.rules_data.setdefault("field_rules", []).append(dialog.result)
            self._refresh_rules_tables()

    def _edit_rule(self) -> None:
        selected = self.rule_tree.selection()
        if not selected:
            return
        index = self.rule_tree.index(selected[0])
        rule = self.rules_data["field_rules"][index]
        specs = self._field_specs(FIELD_RULE_SPECS, self._field_options())
        dialog = FormDialog(self, "Edit field rule", specs, rule)
        self.wait_window(dialog)
        if dialog.result:
            self.rules_data["field_rules"][index] = dialog.result
            self._refresh_rules_tables()

    def _delete_rule(self) -> None:
        selected = self.rule_tree.selection()
        for item in reversed(selected):
            index = self.rule_tree.index(item)
            if 0 <= index < len(self.rules_data.get("field_rules", [])):
                del self.rules_data["field_rules"][index]
        self._refresh_rules_tables()

    def _add_condition(self) -> None:
        specs = self._field_specs(CONDITION_SPECS, self._field_options())
        dialog = FormDialog(self, "Add condition", specs)
        self.wait_window(dialog)
        if dialog.result:
            self.rules_data.setdefault("conditions", []).append(dialog.result)
            self._refresh_rules_tables()

    def _edit_condition(self) -> None:
        selected = self.cond_tree.selection()
        if not selected:
            return
        index = self.cond_tree.index(selected[0])
        condition = self.rules_data["conditions"][index]
        specs = self._field_specs(CONDITION_SPECS, self._field_options())
        dialog = FormDialog(self, "Edit condition", specs, condition)
        self.wait_window(dialog)
        if dialog.result:
            self.rules_data["conditions"][index] = dialog.result
            self._refresh_rules_tables()

    def _delete_condition(self) -> None:
        selected = self.cond_tree.selection()
        for item in reversed(selected):
            index = self.cond_tree.index(item)
            if 0 <= index < len(self.rules_data.get("conditions", [])):
                del self.rules_data["conditions"][index]
        self._refresh_rules_tables()

    # ---- rules file I/O -------------------------------------------------
    @property
    def rules_data(self) -> Dict[str, Any]:
        if not hasattr(self, "_rules_data"):
            self._rules_data: Dict[str, Any] = {"field_rules": [], "conditions": [],
                                                "row_flags": {}}
        return self._rules_data

    @rules_data.setter
    def rules_data(self, value: Dict[str, Any]) -> None:
        self._rules_data = value

    def _collect_rules_from_ui(self) -> Dict[str, Any]:
        row_flags = {key: var.get() for key, var in self.row_vars.items()}
        try:
            row_flags["serial_min_confidence"] = float(self.conf_var.get())
        except ValueError:
            row_flags["serial_min_confidence"] = 0.8
        return {
            "field_rules": self.rules_data.get("field_rules", []),
            "conditions": self.rules_data.get("conditions", []),
            "row_flags": row_flags,
        }

    def _apply_rules_to_ui(self, data: Dict[str, Any]) -> None:
        self.rules_data = data
        flags = data.get("row_flags", {}) or {}
        for key, _label in ROW_FLAG_SPECS:
            self._row_var(key).set(bool(flags.get(key, False)))
        self.conf_var.set(str(flags.get("serial_min_confidence", 0.8)))
        self._refresh_rules_tables()

    def _load_default_rules_silent(self) -> None:
        if os.path.exists(DEFAULT_RULES):
            try:
                with open(DEFAULT_RULES, "r", encoding="utf-8") as fh:
                    self._apply_rules_to_ui(json.load(fh))
                self.rules_var.set(DEFAULT_RULES)
            except (OSError, ValueError):
                pass

    def _load_rules_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self, title="Load rules JSON",
            filetypes=[("JSON", "*.json"), ("All", "*.*")])
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Load failed", str(exc), parent=self)
            return
        self._apply_rules_to_ui(data)
        self.rules_var.set(path)
        messagebox.showinfo("Rules loaded", path, parent=self)

    def _save_rules_file(self) -> None:
        data = self._collect_rules_from_ui()
        path = filedialog.asksaveasfilename(
            parent=self, title="Save rules JSON", defaultextension=".json",
            initialfile="omr_rules.json",
            filetypes=[("JSON", "*.json"), ("All", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc), parent=self)
            return
        self.rules_var.set(path)
        messagebox.showinfo(
            "Rules saved",
            f"{path}\n\nSelect it in the Scan tab (already done).", parent=self)


def main() -> int:
    app = OMRGui()
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())