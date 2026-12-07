"""
OMR Template Designer
=====================
Interactive Tkinter tool that lets you MANUALLY DRAW ROI areas on a scanned OMR
sheet and save them as a reusable JSON template for
`omr_sheet_reader.py`.

You can draw:
  * OMR Grid      -> a bubble grid / block of digit columns (0-9 top-to-bottom)
  * Handwritten   -> a handwritten / manual-entry box
  * Printed       -> a printed area (e.g. the printed serial number)
  * Barcode       -> the 1D barcode region

Regions are drawn in the SAME coordinate space the scanner uses: the sheet is
first perspective-aligned to the scanner's normalized canvas (1000 x 2400 by
default), so the rectangle coordinates saved here map 1:1 onto the scanner's
internal ROIs.

Regions that share the same Field Name are grouped into one field
(e.g. an "OMR Grid" named "Subject Code" + a "Handwritten" box also named
"Subject Code" become the omr_roi / hw_roi of one field).

Controls:
  * Left-drag on the image        -> draw a new region (uses the panel values)
  * Left-click on a drawn region  -> select it
  * Mouse wheel                   -> zoom in / out
  * Delete key                    -> delete the selected region
  * Ctrl+Z                        -> undo last region

Usage:
    py -3 omr_template_designer.py [scanned_image.jpg]
"""

import os
import sys
import json
import datetime

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

# ---------------------------------------------------------------------------
# Reuse the perspective-alignment helpers from the scanner so the template
# coordinates match the scanner's internal canvas exactly.
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import omr_sheet_reader as scanner

# The scanner normalizes every sheet to this canvas; ROIs drawn here are saved
# in the same coordinate space and scale 1:1 when the template is loaded.
CANVAS_W, CANVAS_H = scanner.TARGET_SIZE

# Display name <-> internal kind
KINDS = ["OMR Grid", "Handwritten", "Printed", "Barcode"]
KIND_INTERNAL = {
    "OMR Grid": "grid",
    "Handwritten": "handwritten",
    "Printed": "printed",
    "Barcode": "barcode",
}
KIND_COLORS = {
    "grid": "#00c853",
    "handwritten": "#00b0ff",
    "printed": "#ff9800",
    "barcode": "#e040fb",
}

DEFAULT_TEMPLATE_NAME = "omr_template.json"


class TemplateDesigner:
    def __init__(self, root, initial_image=None):
        self.root = root
        self.root.title("OMR Template Designer")

        self.warped = None          # aligned BGR image (1000x2400)
        self.image_path = None
        self.scale = 0.45           # display zoom
        self._auto_fit = True       # keep the sheet fitted to the window until the user zooms
        self.regions = []           # list of region dicts
        self.selected = None        # index of selected region
        self._photo = None          # keep ref to PhotoImage
        self._img_item = None
        self._drag_start = None     # (x, y) in image coords
        self._drag_rect = None      # canvas item id of live preview

        self._build_ui()

        if initial_image and os.path.exists(initial_image):
            self.load_scan(initial_image)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        toolbar = ttk.Frame(self.root, padding=(6, 6))
        toolbar.pack(side="top", fill="x")
        ttk.Button(toolbar, text="Open Scan...", command=self.on_open_scan).pack(side="left")
        ttk.Button(toolbar, text="Open Template...", command=self.on_open_template).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="Save Template...", command=self.on_save_template).pack(side="left", padx=(6, 0))
        self.info_var = tk.StringVar(value="No image loaded")
        ttk.Label(toolbar, textvariable=self.info_var).pack(side="left", padx=(12, 0))

        body = ttk.Frame(self.root)
        body.pack(side="top", fill="both", expand=True)

        # ---- left control panel ----
        panel = ttk.Frame(body, padding=(8, 8))
        panel.pack(side="left", fill="y")

        ttk.Label(panel, text="Region settings", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        ttk.Label(panel, text="Field name").grid(row=1, column=0, sticky="w")
        self.name_var = tk.StringVar(value="Subject Code")
        ttk.Entry(panel, textvariable=self.name_var, width=22).grid(row=1, column=1, sticky="we", pady=2)

        ttk.Label(panel, text="Kind").grid(row=2, column=0, sticky="w")
        self.kind_var = tk.StringVar(value="OMR Grid")
        ttk.Combobox(panel, textvariable=self.kind_var, values=KINDS, state="readonly", width=20).grid(row=2, column=1, sticky="we", pady=2)

        ttk.Label(panel, text="Columns").grid(row=3, column=0, sticky="w")
        self.cols_var = tk.IntVar(value=6)
        ttk.Spinbox(panel, from_=1, to=10, textvariable=self.cols_var, width=6).grid(row=3, column=1, sticky="w", pady=2)

        ttk.Label(panel, text="Rows (0-9)").grid(row=4, column=0, sticky="w")
        self.rows_var = tk.IntVar(value=10)
        ttk.Spinbox(panel, from_=1, to=10, textvariable=self.rows_var, width=6).grid(row=4, column=1, sticky="w", pady=2)

        ttk.Label(panel, text="Valid digits / col").grid(row=5, column=0, sticky="w")
        self.valid_var = tk.StringVar(value="")
        ttk.Entry(panel, textvariable=self.valid_var, width=22).grid(row=5, column=1, sticky="we", pady=2)
        ttk.Label(panel, text="(e.g.  01;all;all   |  blank = all)", foreground="#666").grid(row=6, column=0, columnspan=2, sticky="w")

        btns = ttk.Frame(panel)
        btns.grid(row=7, column=0, columnspan=2, sticky="we", pady=(8, 4))
        ttk.Button(btns, text="Update Selected", command=self.on_update_selected).grid(
            row=0, column=0, sticky="we", padx=(0, 3), pady=2)
        ttk.Button(btns, text="Delete", command=self.on_delete_selected).grid(
            row=0, column=1, sticky="we", padx=(3, 0), pady=2)
        ttk.Button(btns, text="Undo", command=self.on_undo).grid(
            row=1, column=0, sticky="we", padx=(0, 3), pady=2)
        ttk.Button(btns, text="Clear All", command=self.on_clear).grid(
            row=1, column=1, sticky="we", padx=(3, 0), pady=2)
        btns.columnconfigure(0, weight=1)
        btns.columnconfigure(1, weight=1)

        ttk.Label(panel, text="Regions", font=("Segoe UI", 10, "bold")).grid(row=8, column=0, columnspan=2, sticky="w", pady=(8, 2))
        self.listbox = tk.Listbox(panel, width=34, height=16, activestyle="dotbox")
        self.listbox.grid(row=9, column=0, columnspan=2, sticky="nswe")
        self.listbox.bind("<<ListboxSelect>>", self.on_list_select)

        self.cursor_var = tk.StringVar(value="")
        ttk.Label(panel, textvariable=self.cursor_var, foreground="#666").grid(row=10, column=0, columnspan=2, sticky="w", pady=(6, 0))

        panel.rowconfigure(9, weight=1)
        panel.columnconfigure(1, weight=1)

        # ---- right canvas ----
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(right, background="#303030", highlightthickness=0)
        hbar = ttk.Scrollbar(right, orient="horizontal", command=self.canvas.xview)
        vbar = ttk.Scrollbar(right, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=hbar.set, yscrollcommand=vbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="we")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Motion>", self.on_hover)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Configure>", self.on_canvas_configure)
        self.root.bind("<Delete>", self._on_delete_key)
        self.root.bind("<Control-z>", self._on_undo_key)

    # ------------------------------------------------------------ image load
    def load_scan(self, path):
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", f"Unable to read image:\n{path}")
            return
        try:
            self.warped, info = scanner.align_sheet(img, (CANVAS_W, CANVAS_H))
        except Exception as exc:
            messagebox.showerror("Error", f"Could not align image:\n{exc}")
            return
        note = "aligned"
        if int(info.get("fiducials_used", 0)) < 4:
            note = "unaligned (full-frame fallback)"
        self.image_path = path
        self.info_var.set(
            f"{os.path.basename(path)}  ->  {note} {CANVAS_W}x{CANVAS_H}")
        self._auto_fit = True
        self._fit_scale()
        self.redraw_image()
        self.redraw_overlay()
        # The canvas has no real size until the window is mapped; re-fit once it is.
        self.root.after(60, self._refit_if_auto)

    def _fit_scale(self, cw=None, ch=None):
        if cw is None:
            self.root.update_idletasks()
            cw = self.canvas.winfo_width()
        if ch is None:
            ch = self.canvas.winfo_height()
        cw = max(int(cw), 200)
        ch = max(int(ch), 200)
        self.scale = min(cw / CANVAS_W, ch / CANVAS_H)

    def _refit_if_auto(self):
        if self.warped is None or not self._auto_fit:
            return
        self._fit_scale()
        self.redraw_image()
        self.redraw_overlay()

    def on_canvas_configure(self, event):
        """Keep the sheet fitted to the window while auto-fit is active."""
        if self.warped is None or not self._auto_fit:
            return
        self._fit_scale(event.width, event.height)
        self.redraw_image()
        self.redraw_overlay()

    # -------------------------------------------------------------- drawing
    def redraw_image(self):
        if self.warped is None:
            return
        disp_w = max(1, int(CANVAS_W * self.scale))
        disp_h = max(1, int(CANVAS_H * self.scale))
        rgb = cv2.cvtColor(self.warped, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((disp_w, disp_h), Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(pil)
        if self._img_item is None:
            self._img_item = self.canvas.create_image(0, 0, anchor="nw", image=self._photo, tags="bg")
        else:
            self.canvas.itemconfig(self._img_item, image=self._photo)
            self.canvas.coords(self._img_item, 0, 0)
        self.canvas.configure(scrollregion=(0, 0, disp_w, disp_h))

    def redraw_overlay(self):
        self.canvas.delete("overlay")
        for i, r in enumerate(self.regions):
            x1, y1, x2, y2 = r["roi"]
            color = KIND_COLORS[r["kind"]]
            width = 3 if i == self.selected else 2
            self.canvas.create_rectangle(
                x1 * self.scale, y1 * self.scale, x2 * self.scale, y2 * self.scale,
                outline=color, width=width, tags="overlay")
            label = f'{r["name"]}' + (f' x{r["cols"]}' if r["kind"] == "grid" else "")
            self.canvas.create_text(
                x1 * self.scale + 3, y1 * self.scale + 3, anchor="nw", text=label,
                fill=color, tags="overlay", font=("Segoe UI", 8, "bold"))

    def _to_image(self, event):
        return self.canvas.canvasx(event.x) / self.scale, self.canvas.canvasy(event.y) / self.scale

    def on_press(self, event):
        if self.warped is None:
            return
        self._drag_start = self._to_image(event)

    def on_motion(self, event):
        if self.warped is None:
            return
        ix, iy = self._to_image(event)
        if self._drag_start:
            x1, y1 = self._drag_start
            self.canvas.delete("dragrect")
            self.canvas.create_rectangle(
                x1 * self.scale, y1 * self.scale, ix * self.scale, iy * self.scale,
                outline="#ffffff", dash=(4, 2), width=2, tags=("overlay", "dragrect"))

    def on_hover(self, event):
        if self.warped is None:
            return
        ix, iy = self._to_image(event)
        self.cursor_var.set(f"x: {int(ix)}, y: {int(iy)}")

    def on_release(self, event):
        if self.warped is None or self._drag_start is None:
            return
        ix, iy = self._to_image(event)
        x1, y1 = self._drag_start
        self._drag_start = None
        self.canvas.delete("dragrect")

        if abs(ix - x1) < 6 or abs(iy - y1) < 6:
            # treated as a click -> select region under cursor
            self._select_at(ix, iy)
            return

        roi = [int(round(min(x1, ix))), int(round(min(y1, iy))),
               int(round(max(x1, ix))), int(round(max(y1, iy)))]
        kind = KIND_INTERNAL[self.kind_var.get()]
        valid = self._parse_valid(self.valid_var.get())
        self.regions.append({
            "name": self.name_var.get().strip() or f"Region {len(self.regions) + 1}",
            "kind": kind,
            "roi": roi,
            "cols": int(self.cols_var.get()),
            "rows": int(self.rows_var.get()),
            "valid_digits": valid,
        })
        self.selected = len(self.regions) - 1
        self._refresh_list()
        self.redraw_overlay()

    def _select_at(self, ix, iy):
        for i in range(len(self.regions) - 1, -1, -1):
            x1, y1, x2, y2 = self.regions[i]["roi"]
            if x1 <= ix <= x2 and y1 <= iy <= y2:
                self.selected = i
                self._refresh_list()
                self._load_selected_into_panel()
                self.redraw_overlay()
                return

    def on_wheel(self, event):
        if self.warped is None:
            return
        self._auto_fit = False
        factor = 1.15 if event.delta > 0 else 1 / 1.15
        self.scale = float(np.clip(self.scale * factor, 0.1, 4.0))
        self.redraw_image()
        self.redraw_overlay()

    # ------------------------------------------------------------ list panel
    def _refresh_list(self):
        self.listbox.delete(0, tk.END)
        for i, r in enumerate(self.regions):
            x1, y1, x2, y2 = r["roi"]
            tag = {"grid": f'grid x{r["cols"]}', "handwritten": "hand",
                   "printed": "printed", "barcode": "barcode"}[r["kind"]]
            self.listbox.insert(tk.END, f'{i + 1}. [{tag}] {r["name"]}  ({x1},{y1},{x2},{y2})')
        if self.selected is not None and 0 <= self.selected < len(self.regions):
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(self.selected)

    def _load_selected_into_panel(self):
        if self.selected is None or not (0 <= self.selected < len(self.regions)):
            return
        r = self.regions[self.selected]
        self.name_var.set(r["name"])
        self.kind_var.set({v: k for k, v in KIND_INTERNAL.items()}[r["kind"]])
        self.cols_var.set(r["cols"])
        self.rows_var.set(r["rows"])
        self.valid_var.set(self._format_valid(r["valid_digits"]))

    def on_list_select(self, event):
        sel = self.listbox.curselection()
        if not sel:
            return
        self.selected = sel[0]
        self._load_selected_into_panel()
        self.redraw_overlay()

    def _apply_panel_to(self, idx):
        r = self.regions[idx]
        r["name"] = self.name_var.get().strip() or r["name"]
        r["kind"] = KIND_INTERNAL[self.kind_var.get()]
        r["cols"] = int(self.cols_var.get())
        r["rows"] = int(self.rows_var.get())
        r["valid_digits"] = self._parse_valid(self.valid_var.get())

    def on_update_selected(self):
        if self.selected is None:
            messagebox.showinfo("No selection", "Select a region first.")
            return
        self._apply_panel_to(self.selected)
        self._refresh_list()
        self.redraw_overlay()

    def _focus_is_text_input(self) -> bool:
        """True when the user is typing in a text field (so Delete edits text)."""
        focus = self.root.focus_get()
        if focus is None:
            return False
        try:
            return focus.winfo_class() in {
                "Entry", "TEntry", "Spinbox", "TSpinbox", "Combobox",
                "TCombobox", "Text",
            }
        except tk.TclError:
            return False

    def _on_delete_key(self, event=None):
        if not self._focus_is_text_input():
            self.on_delete_selected()

    def _on_undo_key(self, event=None):
        if not self._focus_is_text_input():
            self.on_undo()

    def on_delete_selected(self):
        if self.selected is None or not self.regions:
            messagebox.showinfo("No selection", "Select a region first.")
            return
        del self.regions[self.selected]
        self.selected = min(self.selected, len(self.regions) - 1) if self.regions else None
        self._refresh_list()
        if self.selected is not None:
            self._load_selected_into_panel()
        self.redraw_overlay()

    def on_undo(self):
        if self.regions:
            self.regions.pop()
            self.selected = len(self.regions) - 1 if self.regions else None
            self._refresh_list()
            if self.selected is not None:
                self._load_selected_into_panel()
            self.redraw_overlay()

    def on_clear(self):
        if self.regions and messagebox.askyesno("Clear all", "Remove all drawn regions?"):
            self.regions = []
            self.selected = None
            self._refresh_list()
            self.redraw_overlay()

    # ------------------------------------------------------ valid-digits I/O
    @staticmethod
    def _parse_valid(text):
        text = (text or "").strip()
        if not text:
            return None
        return [part.strip().lower() for part in text.split(";")]

    @staticmethod
    def _format_valid(valid):
        if not valid:
            return ""
        return ";".join(str(v) for v in valid)

    # ---------------------------------------------------------- open / save
    def on_open_scan(self):
        path = filedialog.askopenfilename(
            title="Open scanned OMR image",
            initialdir=os.path.join(_HERE, "14277") if os.path.isdir(os.path.join(_HERE, "14277")) else _HERE,
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All files", "*.*")])
        if path:
            self.load_scan(path)

    def on_open_template(self):
        path = filedialog.askopenfilename(
            title="Open template", initialdir=_HERE,
            filetypes=[("JSON template", "*.json"), ("All files", "*.*")])
        if not path:
            return
        with open(path, "r", encoding="utf-8") as fh:
            tpl = json.load(fh)
        # Templates may have been drawn on a different canvas size; rescale
        # their ROIs onto this designer's canvas so overlays and saved
        # coordinates stay consistent.
        tpl_canvas = tpl.get("canvas") or [CANVAS_W, CANVAS_H]
        tw, th = float(tpl_canvas[0] or CANVAS_W), float(tpl_canvas[1] or CANVAS_H)
        sx, sy = CANVAS_W / tw, CANVAS_H / th

        def scale_roi(roi):
            x1, y1, x2, y2 = [float(v) for v in roi]
            return [int(round(x1 * sx)), int(round(y1 * sy)),
                    int(round(x2 * sx)), int(round(y2 * sy))]

        self.regions = []
        barcode = tpl.get("barcode_roi")
        if barcode:
            self.regions.append({"name": "Barcode", "kind": "barcode",
                                 "roi": scale_roi(barcode),
                                 "cols": 0, "rows": 10, "valid_digits": None})
        for f in tpl.get("fields", []):
            if f.get("omr_roi"):
                self.regions.append({"name": f.get("name", "Field"), "kind": "grid",
                                     "roi": scale_roi(f["omr_roi"]),
                                     "cols": int(f.get("cols", 6)),
                                     "rows": int(f.get("rows", 10)),
                                     "valid_digits": f.get("valid_digits")})
            if f.get("hw_roi"):
                kind = "printed" if f.get("kind") == "printed" else "handwritten"
                self.regions.append({"name": f.get("name", "Field"), "kind": kind,
                                     "roi": scale_roi(f["hw_roi"]),
                                     "cols": 0, "rows": 10, "valid_digits": None})
        self.selected = None
        self._refresh_list()
        self.redraw_overlay()

    def build_template(self):
        fields, order, groups = [], [], {}
        barcode_roi = None
        for r in self.regions:
            if r["kind"] == "barcode":
                if barcode_roi is None:
                    barcode_roi = list(r["roi"])
                continue
            name = r["name"]
            if name not in groups:
                groups[name] = {"name": name, "kind": "handwritten",
                                "omr_roi": None, "hw_roi": None,
                                "cols": 0, "rows": 10, "valid_digits": None}
                order.append(name)
            g = groups[name]
            if r["kind"] == "grid":
                g["omr_roi"] = list(r["roi"])
                g["cols"] = r["cols"]
                g["rows"] = r["rows"]
                g["valid_digits"] = r["valid_digits"]
                g["kind"] = "grid"
            elif r["kind"] == "printed":
                g["hw_roi"] = list(r["roi"])
                if g["kind"] != "grid":
                    g["kind"] = "printed"
            else:  # handwritten
                g["hw_roi"] = list(r["roi"])
        for name in order:
            fields.append(groups[name])
        return {
            "template_name": "OMR sheet layout",
            "canvas": [CANVAS_W, CANVAS_H],
            "source_image": os.path.basename(self.image_path) if self.image_path else None,
            "created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "barcode_roi": barcode_roi,
            "fields": fields,
        }

    def on_save_template(self):
        if not self.regions:
            messagebox.showinfo("Nothing to save", "Draw at least one region first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save template", initialdir=_HERE, initialfile=DEFAULT_TEMPLATE_NAME,
            defaultextension=".json", filetypes=[("JSON template", "*.json")])
        if not path:
            return
        tpl = self.build_template()
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(tpl, fh, indent=2, ensure_ascii=False)
        messagebox.showinfo("Saved", f"Template saved:\n{path}\n\n{len(tpl['fields'])} field(s).")


def main():
    initial = sys.argv[1] if len(sys.argv) > 1 else None
    root = tk.Tk()
    root.geometry("1200x900")
    TemplateDesigner(root, initial_image=initial)
    root.mainloop()


if __name__ == "__main__":
    main()
