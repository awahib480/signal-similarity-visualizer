"""
Run from the project root:
    python -m src.main
"""

from __future__ import annotations

import traceback
from fractions import Fraction
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)

from src.signal_generator import generate_signal
from src.file_handler import load_signal

from src.signal_operations import (
    shift_signal,
    reverse_signal,
    scale_signal,
    add_signals,
    subtract_signals,
    multiply_signals,
    add_constant,
    subtract_constant,
    multiply_by_constant,
    convolve_signals,
    add_noise,
    apply_filter,
)

from src.similarity_metrics import (
    estimate_lag,
    compare_signals,
    compare_before_after_alignment,
    compare_multiple_signals,
)

from src.visualization import (
    plot_waveform_comparison,
    plot_overlaid_signals,
    plot_residual_signal,
    plot_correlation_vs_lag,
    calculate_fft_spectrum,
)

from src.export_handler import (
    save_signal_csv,
    save_signal_mat,
    save_plot_image,
    save_comparison_csv,
)


class SignalVisualizerApp:
    """Main desktop application."""

    # ---------------------------------------------------------
    # VISUAL DESIGN TOKENS
    # ---------------------------------------------------------

    COLORS = {
        "window": "#F3F6FB",
        "surface": "#FFFFFF",
        "surface_soft": "#F8FAFD",
        "sidebar": "#111827",
        "sidebar_card": "#1F2937",
        "sidebar_muted": "#9CA3AF",
        "sidebar_text": "#F9FAFB",
        "ink": "#172033",
        "muted": "#667085",
        "line": "#E4E9F1",
        "primary": "#3759D7",
        "primary_hover": "#2948BB",
        "primary_soft": "#EAF0FF",
        "teal": "#0F9D91",
        "teal_soft": "#E6F7F4",
        "orange": "#D97706",
        "orange_soft": "#FFF4E5",
        "red": "#D64545",
        "red_soft": "#FDECEC",
        "green": "#16845B",
        "green_soft": "#E8F7EF",
        "plot_blue": "#3156C9",
        "plot_orange": "#E28B36",
        "plot_teal": "#159A91",
        "plot_purple": "#805AD5",
        "plot_grid": "#E6EAF2",
    }

    FONT = "Segoe UI"
    MONO_FONT = "Consolas"

    LEFT_WIDTH = 300
    RIGHT_WIDTH = 340
    METRIC_KEYS = ("LAG", "PEAK CORR", "MSE", "PEARSON", "SNR (dB)")

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Signal Similarity Visualizer | DSP Studio")
        self.root.geometry("1600x950")
        self.root.minsize(1280, 740)
        self.root.configure(bg=self.COLORS["window"])

        # Waveform zoom control (1x to 5x) and signal layout (Stacked/Overlaid).
        self.waveform_zoom_var = tk.DoubleVar(value=1.0)
        self.view_mode_var = tk.StringVar(value="Stacked")
        self._zoom_after_id = None

        # Core signal state. The reference signal is never overwritten.
        self.original_time = None
        self.original_signal = None
        self.original_sampling_rate = None

        self.second_signal = None
        self.second_sampling_rate = None
        self.second_source = None
        self.second_time = None


        self.current_signal_type = None
        self.current_source = None

        self.plot_figures = {}
        self.plot_canvases = {}
        self.comparison_results_df = None
        self.comparison_tree = None
        self._status_after_id = None

        # Variables used by the DSP workflow.
        self.signal_type_var = tk.StringVar(value="sine")
        self.amplitude_var = tk.StringVar(value="1.0")
        self.frequency_var = tk.StringVar(value="5.0")
        self.sampling_rate_var = tk.StringVar(value="1000")
        self.duration_var = tk.StringVar(value="1.0")
        self.phase_var = tk.StringVar(value="0.0")
        self.impulse_index_var = tk.StringVar(value="0")
        self.step_index_var = tk.StringVar(value="0")

        self.operation_var = tk.StringVar(value="Time Shifting")
        self.operand_mode_var = tk.StringVar(value="Second signal")
        self.operand_value_var = tk.StringVar(value="1.0")
        self.shift_var = tk.StringVar(value="10")
        self.scale_var = tk.StringVar(value="2.0")
        self.noise_var = tk.StringVar(value="0.1")
        self.filter_type_var = tk.StringVar(value="lowpass")
        self.filter_method_var = tk.StringVar(value="IIR")
        self.cutoff_var = tk.StringVar(value="100")
        self.low_cutoff_var = tk.StringVar(value="50")
        self.high_cutoff_var = tk.StringVar(value="150")
        self.filter_order_var = tk.StringVar(value="4")

        self.normalization_var = tk.StringVar(value="None")

        self.include_second_var = tk.BooleanVar(value=True)
        self.include_shifted_var = tk.BooleanVar(value=True)
        self.include_scaled_var = tk.BooleanVar(value=True)
        self.include_noisy_var = tk.BooleanVar(value=True)
        self.include_filtered_var = tk.BooleanVar(value=True)
        self.multi_shift_var = tk.StringVar(value="10")
        self.multi_scale_var = tk.StringVar(value="2.0")
        self.multi_noise_var = tk.StringVar(value="0.1")

        self._configure_styles()
        self._build_application()
        self.update_plot()
        self._update_signal_summary()
        self._update_signal_information()
        self._set_status("Ready — generate or import a signal to begin.", "neutral")

    # =========================================================
    # STYLING
    # =========================================================

    def _configure_styles(self):
        """Configure ttk widgets to use a consistent visual system."""
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            ".",
            font=(self.FONT, 9),
            background=self.COLORS["window"],
            foreground=self.COLORS["ink"],
        )
        style.configure("TFrame", background=self.COLORS["window"])
        style.configure("Surface.TFrame", background=self.COLORS["surface"])
        style.configure("Soft.TFrame", background=self.COLORS["surface_soft"])
        style.configure(
            "TLabel",
            background=self.COLORS["window"],
            foreground=self.COLORS["ink"],
        )
        style.configure(
            "Surface.TLabel",
            background=self.COLORS["surface"],
            foreground=self.COLORS["ink"],
        )
        style.configure(
            "Muted.TLabel",
            background=self.COLORS["window"],
            foreground=self.COLORS["muted"],
        )
        style.configure(
            "SurfaceMuted.TLabel",
            background=self.COLORS["surface"],
            foreground=self.COLORS["muted"],
        )
        style.configure("Sidebar.TFrame", background=self.COLORS["sidebar"])
        style.configure(
            "Sidebar.TLabel",
            background=self.COLORS["sidebar"],
            foreground=self.COLORS["sidebar_text"],
        )
        style.configure(
            "SidebarMuted.TLabel",
            background=self.COLORS["sidebar"],
            foreground=self.COLORS["sidebar_muted"],
        )
        style.configure(
            "Card.TLabelframe",
            background=self.COLORS["surface"],
            bordercolor=self.COLORS["line"],
            relief="solid",
            borderwidth=1,
        )
        style.configure(
            "Card.TLabelframe.Label",
            background=self.COLORS["surface"],
            foreground=self.COLORS["ink"],
            font=(self.FONT, 8, "bold"),
        )
        style.configure(
            "TEntry",
            fieldbackground="#FFFFFF",
            foreground=self.COLORS["ink"],
            bordercolor=self.COLORS["line"],
            lightcolor=self.COLORS["line"],
            darkcolor=self.COLORS["line"],
            padding=(6, 4),
        )
        style.map(
            "TEntry",
            bordercolor=[("focus", self.COLORS["primary"])],
            lightcolor=[("focus", self.COLORS["primary"])],
        )
        style.configure(
            "TCombobox",
            fieldbackground="#FFFFFF",
            background="#FFFFFF",
            foreground=self.COLORS["ink"],
            arrowcolor=self.COLORS["muted"],
            bordercolor=self.COLORS["line"],
            padding=(5, 3),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#FFFFFF")],
            foreground=[("readonly", self.COLORS["ink"])],
            bordercolor=[("focus", self.COLORS["primary"])],
        )
        style.configure(
            "Primary.TButton",
            background=self.COLORS["primary"],
            foreground="#FFFFFF",
            borderwidth=0,
            padding=(10, 7),
            font=(self.FONT, 8, "bold"),
        )
        style.map(
            "Primary.TButton",
            background=[
                ("disabled", "#AAB7E8"),
                ("active", self.COLORS["primary_hover"]),
                ("pressed", self.COLORS["primary_hover"]),
            ],
            foreground=[("disabled", "#F5F6FA"), ("!disabled", "#FFFFFF")],
        )
        style.configure(
            "Secondary.TButton",
            background="#EEF2F8",
            foreground=self.COLORS["ink"],
            borderwidth=0,
            padding=(8, 6),
            font=(self.FONT, 8, "bold"),
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#E0E7F2"), ("pressed", "#D7E0EF")],
        )
        style.configure(
            "Sidebar.TButton",
            background=self.COLORS["sidebar_card"],
            foreground=self.COLORS["sidebar_text"],
            borderwidth=0,
            padding=(8, 6),
            font=(self.FONT, 8, "bold"),
        )
        style.map(
            "Sidebar.TButton",
            background=[("active", "#344256"), ("pressed", "#344256")],
        )
        style.configure(
            "Danger.TButton",
            background=self.COLORS["red_soft"],
            foreground=self.COLORS["red"],
            borderwidth=0,
            padding=(8, 6),
            font=(self.FONT, 8, "bold"),
        )
        style.map("Danger.TButton", background=[("active", "#F9DADA")])
        style.configure(
            "TCheckbutton",
            background=self.COLORS["surface"],
            foreground=self.COLORS["ink"],
            font=(self.FONT, 9),
        )
        style.configure(
            "Sidebar.TCheckbutton",
            background=self.COLORS["sidebar_card"],
            foreground="#DCE5F2",
            font=(self.FONT, 8),
        )
        style.map(
            "TCheckbutton",
            background=[("active", self.COLORS["surface"])],
            foreground=[("disabled", self.COLORS["muted"])],
        )
        style.configure(
            "TNotebook",
            background=self.COLORS["surface"],
            borderwidth=0,
            tabmargins=(4, 5, 4, 0),
        )
        style.configure(
            "TNotebook.Tab",
            background="#EDF1F7",
            foreground=self.COLORS["muted"],
            padding=(10, 7),
            font=(self.FONT, 8, "bold"),
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[
                ("selected", self.COLORS["surface"]),
                ("active", "#E4EAF5"),
            ],
            foreground=[
                ("selected", self.COLORS["primary"]),
                ("active", self.COLORS["ink"]),
            ],
        )
        style.configure(
            "Treeview",
            background="#FFFFFF",
            fieldbackground="#FFFFFF",
            foreground=self.COLORS["ink"],
            rowheight=30,
            bordercolor=self.COLORS["line"],
            borderwidth=1,
            font=(self.FONT, 9),
        )
        style.configure(
            "Treeview.Heading",
            background="#F1F4F9",
            foreground=self.COLORS["ink"],
            relief="flat",
            padding=(8, 8),
            font=(self.FONT, 8, "bold"),
        )
        style.map(
            "Treeview",
            background=[("selected", self.COLORS["primary_soft"])],
            foreground=[("selected", self.COLORS["ink"])],
        )
        style.configure(
            "Horizontal.TProgressbar",
            troughcolor="#E7ECF4",
            background=self.COLORS["primary"],
            borderwidth=0,
        )

        # Compact tab strip used by the left and right control panels.
        style.configure(
            "Side.TNotebook",
            background=self.COLORS["sidebar"],
            borderwidth=0,
            tabmargins=(0, 0, 0, 4),
        )
        style.configure(
            "Side.TNotebook.Tab",
            background=self.COLORS["sidebar_card"],
            foreground=self.COLORS["sidebar_muted"],
            padding=(8, 6),
            font=(self.FONT, 8, "bold"),
            borderwidth=0,
        )
        style.map(
            "Side.TNotebook.Tab",
            background=[("selected", self.COLORS["primary"]), ("active", "#344256")],
            foreground=[("selected", "#FFFFFF"), ("active", "#FFFFFF")],
        )

    # =========================================================
    # MAIN WINDOW LAYOUT  (left | centre | right)
    # =========================================================

    def _build_application(self):
        """Header, left panel, centre workspace, right panel, status bar."""
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()

        body = ttk.Frame(self.root)
        body.grid(row=1, column=0, sticky="nsew", padx=10, pady=(6, 6))
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=0)   # left: fixed width
        body.grid_columnconfigure(1, weight=1)   # centre: takes all spare space
        body.grid_columnconfigure(2, weight=0)   # right: fixed width

        self._build_left_panel(body)
        self._build_workspace(body)
        self._build_right_panel(body)
        self._build_status_bar()

    def _build_header(self):
        C = self.COLORS
        header = tk.Frame(self.root, bg=C["surface"], height=42)
        header.grid(row=0, column=0, sticky="ew")
        header.pack_propagate(False)

        tk.Label(
            header,
            text="DSP STUDIO",
            bg=C["surface"],
            fg=C["primary"],
            font=(self.FONT, 8, "bold"),
        ).pack(side=tk.LEFT, padx=(16, 10))
        tk.Label(
            header,
            text="Signal Similarity Visualizer",
            bg=C["surface"],
            fg=C["ink"],
            font=(self.FONT, 12, "bold"),
        ).pack(side=tk.LEFT)

        tk.Frame(self.root, bg=C["line"], height=1).grid(
            row=0, column=0, sticky="sew"
        )

    # ---------------------------------------------------------
    # Side panels
    # ---------------------------------------------------------

    def _build_tabbed_panel(self, parent, column, width, padx, tabs):
        """Fixed-width panel whose sections live in tabs. tabs = [(label, builder)]."""
        C = self.COLORS
        outer = tk.Frame(parent, bg=C["sidebar"], width=width, highlightthickness=0)
        outer.grid(row=0, column=column, sticky="ns", padx=padx)
        outer.grid_propagate(False)
        outer.grid_rowconfigure(0, weight=1)
        outer.grid_columnconfigure(0, weight=1)

        notebook = ttk.Notebook(outer, style="Side.TNotebook")
        notebook.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

        for label, builder in tabs:
            page = tk.Frame(notebook, bg=C["sidebar"])
            page.grid_rowconfigure(0, weight=1)
            page.grid_columnconfigure(0, weight=1)
            notebook.add(page, text=label)
            inner = self._scroll_page(page)
            builder(inner)
            self._cap_wraplengths(inner, width - 80)
        return notebook

    def _scroll_page(self, page):
        """Scrollable area inside a tab. The scrollbar only appears when needed."""
        C = self.COLORS
        canvas = tk.Canvas(page, bg=C["sidebar"], highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(page, orient="vertical", command=canvas.yview)

        def on_scroll(first, last):
            if float(first) <= 0.0 and float(last) >= 1.0:
                scrollbar.grid_remove()
            else:
                scrollbar.grid()
            scrollbar.set(first, last)

        canvas.configure(yscrollcommand=on_scroll)
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        inner = tk.Frame(canvas, bg=C["sidebar"])
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind(
            "<Configure>",
            lambda _e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda e: canvas.itemconfigure(window_id, width=e.width),
        )

        def on_wheel(event):
            if getattr(event, "delta", 0):
                canvas.yview_scroll(int(-event.delta / 120), "units")
            elif getattr(event, "num", None) == 4:
                canvas.yview_scroll(-3, "units")
            elif getattr(event, "num", None) == 5:
                canvas.yview_scroll(3, "units")

        def bind_wheel(_e=None):
            canvas.bind_all("<MouseWheel>", on_wheel)
            canvas.bind_all("<Button-4>", on_wheel)
            canvas.bind_all("<Button-5>", on_wheel)

        def unbind_wheel(_e=None):
            canvas.unbind_all("<MouseWheel>")
            canvas.unbind_all("<Button-4>")
            canvas.unbind_all("<Button-5>")

        for widget in (canvas, inner):
            widget.bind("<Enter>", bind_wheel)
            widget.bind("<Leave>", unbind_wheel)
        return inner

    def _cap_wraplengths(self, widget, limit):
        """Keep long wrapped labels from being clipped by the side panels."""
        for child in widget.winfo_children():
            if isinstance(child, tk.Label):
                try:
                    if int(str(child.cget("wraplength"))) > limit:
                        child.config(wraplength=limit)
                except (ValueError, tk.TclError):
                    pass
            self._cap_wraplengths(child, limit)

    def _build_left_panel(self, parent):
        """Left: Generate signal (tabs: Generate | Signals)."""
        self._build_tabbed_panel(
            parent, 0, self.LEFT_WIDTH, (0, 8),
            [
                ("Generate", self._build_signal_generator_card),
                ("Signals", self._build_signal_manager_card),
            ],
        )

    def _build_right_panel(self, parent):
        """Right: Operation / visual options (tabs)."""
        self.right_tabs = self._build_tabbed_panel(
            parent, 2, self.RIGHT_WIDTH, (8, 0),
            [
                ("View", self._build_visual_options_card),
                ("Operate", self._build_operations_card),
                ("Analyze", self._build_similarity_card),
                ("Compare", self._build_multi_compare_card),
                ("Export", self._build_export_card),
            ],
        )

    def _build_visual_options_card(self, parent):
        C = self.COLORS
        _, body = self._sidebar_card(
            parent,
            "Visual options",
            "Control how signals are drawn in the main view.",
        )

        combo = self._sidebar_combo(
            body, "Signal layout", self.view_mode_var, ["Stacked", "Overlaid"]
        )
        combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self._update_signal_workspace_plot(),
        )

        self._sidebar_label(body, "Vertical zoom (1× – 5×)")
        tk.Scale(
            body,
            from_=1.0,
            to=5.0,
            resolution=0.25,
            orient=tk.HORIZONTAL,
            variable=self.waveform_zoom_var,
            showvalue=True,
            bg=C["sidebar_card"],
            fg="#FFFFFF",
            troughcolor="#3A485C",
            activebackground=C["primary"],
            highlightthickness=0,
            bd=0,
            command=self._on_waveform_zoom,
        ).pack(fill="x")

        self._sidebar_button(body, "Refresh plots", self.update_plot)

    def _on_waveform_zoom(self, _value=None):
        """Debounced so dragging the slider doesn't redraw every plot per tick."""
        if self._zoom_after_id is not None:
            self.root.after_cancel(self._zoom_after_id)
        self._zoom_after_id = self.root.after(120, self._apply_zoom)

    def _apply_zoom(self):
        self._zoom_after_id = None
        self.update_plot()

    # ---------------------------------------------------------
    # Centre: visualization (big) + metrics strip (bottom)
    # ---------------------------------------------------------

    def _build_workspace(self, parent):
        workspace = ttk.Frame(parent)
        workspace.grid(row=0, column=1, sticky="nsew")
        workspace.grid_rowconfigure(0, weight=1)   # plots get all spare height
        workspace.grid_columnconfigure(0, weight=1)

        self._build_visualization_area(workspace)
        self._build_metrics_strip(workspace)

    def _build_visualization_area(self, parent):
        C = self.COLORS
        host = tk.Frame(
            parent,
            bg=C["surface"],
            highlightbackground=C["line"],
            highlightthickness=1,
        )
        host.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        host.grid_rowconfigure(1, weight=1)
        host.grid_columnconfigure(0, weight=1)

        toolbar = tk.Frame(host, bg=C["surface"])
        toolbar.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 2))
        toolbar.grid_columnconfigure(0, weight=1)

        tk.Label(
            toolbar,
            text="MAIN SIGNAL VISUALIZATION",
            bg=C["surface"],
            fg=C["ink"],
            font=(self.FONT, 9, "bold"),
        ).grid(row=0, column=0, sticky="w")

        self.workspace_state = tk.Label(
            toolbar,
            text="●  WAITING FOR SIGNAL",
            bg=C["orange_soft"],
            fg=C["orange"],
            padx=9,
            pady=3,
            font=(self.FONT, 8, "bold"),
        )
        self.workspace_state.grid(row=0, column=1, sticky="e")

        self.plot_notebook = ttk.Notebook(host)
        self.plot_notebook.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

        self.plot_tab_frames = {}
        self.tab_names = [
            "Signal Workspace",
            "Waveform Comparison",
            "Overlaid Signals",
            "Residual",
            "Correlation vs Lag",
            "FFT Spectrum",
            "Multi-Signal Comparison",
        ]
        for tab_name in self.tab_names:
            frame = tk.Frame(self.plot_notebook, bg=C["surface"])
            self.plot_notebook.add(frame, text=tab_name)
            self.plot_tab_frames[tab_name] = frame

        self._build_signal_workspace_tab()
        self._build_multi_comparison_tab()

        self.plot_notebook.bind("<<NotebookTabChanged>>", self._on_plot_tab_changed)

    def _build_signal_workspace_tab(self):
        """First tab: the plot fills the whole tab."""
        tab = self.plot_tab_frames["Signal Workspace"]
        tab.grid_rowconfigure(0, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        self.signal_workspace_plot = tk.Frame(tab, bg=self.COLORS["surface"])
        self.signal_workspace_plot.grid(
            row=0, column=0, sticky="nsew", padx=4, pady=4
        )
        self.signal_workspace_plot.grid_rowconfigure(0, weight=1)
        self.signal_workspace_plot.grid_columnconfigure(0, weight=1)

    def _build_multi_comparison_tab(self):
        tab = self.plot_tab_frames["Multi-Signal Comparison"]
        tab.grid_rowconfigure(1, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        self.comparison_status_label = tk.Label(
            tab,
            text="Choose candidates in the Compare tab (right), then select Compare all.",
            bg=self.COLORS["surface"],
            fg=self.COLORS["muted"],
            font=(self.FONT, 9),
            anchor="w",
            justify="left",
            wraplength=620,
        )
        self.comparison_status_label.grid(
            row=0, column=0, sticky="ew", padx=15, pady=12
        )

        self.copy_comparison_button = ttk.Button(
            tab,
            text="Copy selected / all results",
            style="Secondary.TButton",
            command=self.copy_comparison_rows,
        )
        self.copy_comparison_button.grid(
            row=0, column=1, sticky="e", padx=15, pady=12
        )

        self.comparison_table_container = tk.Frame(tab, bg=self.COLORS["surface"])
        self.comparison_table_container.grid(
            row=1, column=0, columnspan=2, sticky="nsew", padx=12, pady=(0, 12)
        )
        self.comparison_tree = None

    def _build_metrics_strip(self, parent):
        """Bottom of the centre column: compact signal info + similarity metrics."""
        C = self.COLORS
        strip = tk.Frame(
            parent,
            bg=C["surface"],
            highlightbackground=C["line"],
            highlightthickness=1,
        )
        strip.grid(row=1, column=0, sticky="ew")
        strip.grid_columnconfigure(0, weight=1)

        head = tk.Frame(strip, bg=C["surface"])
        head.grid(row=0, column=0, sticky="ew", padx=10, pady=(6, 3))
        head.grid_columnconfigure(1, weight=1)
        tk.Label(
            head,
            text="METRICS",
            bg=C["surface"],
            fg=C["ink"],
            font=(self.FONT, 8, "bold"),
        ).grid(row=0, column=0, sticky="w")
        self.info_label = tk.Label(
            head,
            text="No signal loaded",
            bg=C["surface"],
            fg=C["muted"],
            font=(self.FONT, 8),
            anchor="e",
        )
        self.info_label.grid(row=0, column=1, sticky="e", padx=(12, 0))

        row = tk.Frame(strip, bg=C["surface"])
        row.grid(row=1, column=0, sticky="ew", padx=6, pady=(0, 6))

        tiles = [
            ("LAG", "primary"),
            ("PEAK CORR", "teal"),
            ("MSE", "plot_purple"),
            ("PEARSON", "orange"),
            ("SNR (dB)", "green"),
        ]

        self.summary_values = {}
        for col, (title, accent) in enumerate(tiles):
            row.grid_columnconfigure(col, weight=1, uniform="metric")
            card = tk.Frame(
                row,
                bg=C["surface"],
                highlightbackground=C["line"],
                highlightthickness=1,
            )
            card.grid(row=0, column=col, sticky="nsew", padx=3)
            tk.Frame(card, bg=C[accent], height=2).pack(fill="x")
            tk.Label(
                card,
                text=title,
                bg=C["surface"],
                fg=C["muted"],
                font=(self.FONT, 7, "bold"),
            ).pack(anchor="w", padx=7, pady=(3, 0))
            label = tk.Label(
                card,
                text="—",
                bg=C["surface"],
                fg=C["ink"],
                font=(self.FONT, 10, "bold"),
            )
            label.pack(anchor="w", padx=7, pady=(0, 4))
            self.summary_values[title] = label

    def _update_metric_tiles(self, lag_info, after_metrics):
        """Fill the lag / error tiles after a similarity analysis."""
        self.summary_values["LAG"].config(text=f"{lag_info['lag_samples']}")
        self.summary_values["PEAK CORR"].config(
            text=f"{lag_info['peak_correlation']:.4f}"
        )
        if after_metrics is None:
            for key in ("MSE", "PEARSON", "SNR (dB)"):
                self.summary_values[key].config(text="n/a")
        else:
            self.summary_values["MSE"].config(text=f"{after_metrics['MSE']:.4g}")
            self.summary_values["PEARSON"].config(
                text=f"{after_metrics['Pearson']:.4f}"
            )
            self.summary_values["SNR (dB)"].config(
                text=f"{after_metrics['SNR (dB)']:.2f}"
            )

    def _build_status_bar(self):
        bar = tk.Frame(self.root, bg="#E9EEF6", height=29)
        bar.grid(row=2, column=0, sticky="ew")
        bar.grid_propagate(False)
        bar.grid_columnconfigure(0, weight=1)

        self.status_label = tk.Label(
            bar,
            text="Ready",
            bg="#E9EEF6",
            fg=self.COLORS["muted"],
            font=(self.FONT, 8),
            anchor="w",
        )
        self.status_label.grid(row=0, column=0, sticky="ew", padx=17)

        tk.Label(
            bar,
            text="SIGNAL SIMILARITY VISUALIZER  •  DSP PROJECT",
            bg="#E9EEF6",
            fg="#8792A5",
            font=(self.FONT, 7, "bold"),
        ).grid(row=0, column=1, sticky="e", padx=17)

    # =========================================================
    # SIDEBAR CARD BUILDERS
    # =========================================================

    def _sidebar_card(self, parent, title, subtitle=None):
        """Compact card. The subtitle is accepted for compatibility but not shown."""
        C = self.COLORS
        card = tk.Frame(
            parent,
            bg=C["sidebar_card"],
            highlightbackground="#344256",
            highlightthickness=1,
        )
        card.pack(fill="x", padx=4, pady=(4, 6))

        header = tk.Frame(card, bg=C["sidebar_card"])
        header.pack(fill="x", padx=10, pady=(9, 0))
        tk.Label(
            header,
            text=title.upper(),
            bg=C["sidebar_card"],
            fg="#FFFFFF",
            font=(self.FONT, 8, "bold"),
        ).pack(anchor="w")

        body = tk.Frame(card, bg=C["sidebar_card"])
        body.pack(fill="x", padx=10, pady=(0, 10))
        return card, body

    def _sidebar_label(self, parent, text, top=7):
        tk.Label(
            parent,
            text=text,
            bg=self.COLORS["sidebar_card"],
            fg="#D4DCE8",
            font=(self.FONT, 8),
        ).pack(anchor="w", pady=(top, 3))

    def _sidebar_entry(self, parent, text, variable, width=12):
        self._sidebar_label(parent, text)
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.pack(fill="x", pady=(0, 2))
        return entry

    def _sidebar_combo(self, parent, text, variable, values):
        self._sidebar_label(parent, text)
        combo = ttk.Combobox(
            parent,
            textvariable=variable,
            values=values,
            state="readonly",
        )
        combo.pack(fill="x", pady=(0, 2))
        return combo

    def _sidebar_button(self, parent, text, command, primary=False):
        button = ttk.Button(
            parent,
            text=text,
            command=command,
            style="Primary.TButton" if primary else "Sidebar.TButton",
        )
        button.pack(fill="x", pady=(9, 0))
        return button

    def _sidebar_check(self, parent, text, variable):
        check = ttk.Checkbutton(
            parent,
            text=text,
            variable=variable,
            style="Sidebar.TCheckbutton",
        )
        check.pack(anchor="w", pady=2)
        return check

    def _build_signal_generator_card(self, parent):
        _, body = self._sidebar_card(
            parent,
            "Signal generator",
            "Configure one waveform and generate it as either input signal.",
        )

        self._sidebar_combo(
            body,
            "Signal waveform",
            self.signal_type_var,
            ["sine", "square", "triangular", "sawtooth", "impulse", "step"],
        )

        row1 = tk.Frame(body, bg=self.COLORS["sidebar_card"])
        row1.pack(fill="x")
        for column in (0, 1):
            row1.grid_columnconfigure(column, weight=1, uniform="generator")
        self._mini_field(row1, "Amplitude", self.amplitude_var, 0, 0)
        self._mini_field(row1, "Frequency (Hz)", self.frequency_var, 0, 1)

        row2 = tk.Frame(body, bg=self.COLORS["sidebar_card"])
        row2.pack(fill="x")
        for column in (0, 1):
            row2.grid_columnconfigure(column, weight=1, uniform="generator")
        self._mini_field(row2, "Sampling rate (Hz)", self.sampling_rate_var, 0, 0)
        self._mini_field(row2, "Duration (s)", self.duration_var, 0, 1)

        row3 = tk.Frame(body, bg=self.COLORS["sidebar_card"])
        row3.pack(fill="x")
        for column in (0, 1):
            row3.grid_columnconfigure(column, weight=1, uniform="generator")
        self._mini_field(row3, "Phase (rad)", self.phase_var, 0, 0)
        self._mini_field(row3, "Impulse index", self.impulse_index_var, 0, 1)

        self._sidebar_entry(body, "Step index", self.step_index_var)
        self._sidebar_button(
            body,
            "Generate reference signal",
            lambda: self.generate_and_plot(target="reference"),
            primary=True,
        )
        self._sidebar_button(
            body,
            "Generate second signal",
            lambda: self.generate_and_plot(target="second"),
        )

    def _mini_field(self, parent, label, variable, row, column):
        cell = tk.Frame(parent, bg=self.COLORS["sidebar_card"])
        cell.grid(
            row=row,
            column=column,
            sticky="ew",
            padx=(0, 7 if column == 0 else 0),
        )
        tk.Label(
            cell,
            text=label,
            bg=self.COLORS["sidebar_card"],
            fg="#D4DCE8",
            font=(self.FONT, 7),
        ).pack(anchor="w", pady=(7, 3))
        ttk.Entry(cell, textvariable=variable).pack(fill="x")

    def _build_signal_manager_card(self, parent):
        _, body = self._sidebar_card(
            parent,
            "Signal manager",
            "Import either input independently. CSV/TXT files use the sampling rates set in Generate and Signals.",
        )

        self.original_source_sidebar = tk.Label(
            body,
            text="REFERENCE  •  No signal loaded",
            bg="#27364A",
            fg="#DCE7F8",
            font=(self.FONT, 8, "bold"),
            padx=9,
            pady=8,
            anchor="w",
            justify="left",
            wraplength=270,
        )
        self.original_source_sidebar.pack(fill="x", pady=(1, 6))

        self.second_signal_label = tk.Label(
            body,
            text="SECOND INPUT  •  Not loaded",
            bg="#27364A",
            fg="#DCE7F8",
            font=(self.FONT, 8),
            padx=9,
            pady=8,
            anchor="w",
            justify="left",
            wraplength=270,
        )
        self.second_signal_label.pack(fill="x", pady=2)

        self._sidebar_button(
            body,
            "Import / replace reference",
            self.import_signal,
        )
        self._sidebar_button(
            body,
            "Import / replace second signal",
            self.load_second_signal,
        )
        tk.Label(
            body,
            text=(
                "CSV/TXT: sampling rate is requested during import "
                "(defaults to the reference rate).\n"
                "WAV: sampling rate is detected automatically."
            ),
            bg=self.COLORS["sidebar_card"],
            fg=self.COLORS["sidebar_muted"],
            font=(self.FONT, 7),
            justify="left",
            anchor="w",
            wraplength=255,
        ).pack(fill="x", pady=(7, 1))
        self._sidebar_button(body, "Remove second signal", self.clear_second_signal)


    def _build_operations_card(self, parent):
        C = self.COLORS
        _, body = self._sidebar_card(parent, "Signal operations")

        combo = self._sidebar_combo(
            body,
            "Operation",
            self.operation_var,
            [
                "Time Shifting",
                "Signal Reversal",
                "Amplitude Scaling",
                "Addition",
                "Subtraction",
                "Multiplication",
                "Convolution",
                "Noise Addition",
                "Filtering",
            ],
        )
        combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_operation_fields())

        self.op_params = tk.Frame(body, bg=C["sidebar_card"])
        self.op_params.pack(fill="x")

        def group(container):
            return tk.Frame(container, bg=C["sidebar_card"])

        self.op_shift_frame = group(self.op_params)
        self._sidebar_entry(self.op_shift_frame, "Shift (samples)", self.shift_var)

        self.op_scale_frame = group(self.op_params)
        self._sidebar_entry(self.op_scale_frame, "Amplitude scale factor", self.scale_var)

        self.op_noise_frame = group(self.op_params)
        self._sidebar_entry(
            self.op_noise_frame, "Noise standard deviation", self.noise_var
        )

        # Addition, subtraction and multiplication can use either a second
        # signal or a user-entered scalar value.
        self.op_arithmetic_frame = group(self.op_params)
        operand_combo = self._sidebar_combo(
            self.op_arithmetic_frame,
            "Operand source",
            self.operand_mode_var,
            ["Second signal", "Constant value"],
        )
        operand_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._refresh_operation_fields()
        )
        self.op_constant_frame = group(self.op_arithmetic_frame)
        self._sidebar_entry(
            self.op_constant_frame,
            "Numeric value",
            self.operand_value_var,
        )

        self.op_filter_frame = group(self.op_params)
        type_combo = self._sidebar_combo(
            self.op_filter_frame,
            "Filter response",
            self.filter_type_var,
            ["lowpass", "highpass", "bandpass"],
        )
        type_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._refresh_operation_fields()
        )
        self._sidebar_combo(
            self.op_filter_frame, "Filter design", self.filter_method_var, ["IIR", "FIR"]
        )
        self.op_cutoff_frame = group(self.op_filter_frame)
        self._sidebar_entry(self.op_cutoff_frame, "Cutoff frequency (Hz)", self.cutoff_var)
        self.op_band_frame = group(self.op_filter_frame)
        self._sidebar_entry(self.op_band_frame, "Lower cutoff (Hz)", self.low_cutoff_var)
        self._sidebar_entry(self.op_band_frame, "Upper cutoff (Hz)", self.high_cutoff_var)
        self.op_order_frame = group(self.op_filter_frame)
        self._sidebar_entry(self.op_order_frame, "Filter order", self.filter_order_var)

        self.op_hint_label = tk.Label(
            self.op_params,
            text="",
            bg=C["sidebar_card"],
            fg=C["sidebar_muted"],
            font=(self.FONT, 8),
            justify="left",
            anchor="w",
            wraplength=250,
        )

        self._sidebar_button(
            body,
            "Apply selected operation",
            self.apply_selected_operation,
            primary=True,
        )
        self._sidebar_button(body, "Clear second signal", self.clear_second_signal)
        self._refresh_operation_fields()

    def _refresh_operation_fields(self):
        """Show only the parameters relevant to the selected operation."""
        operation = self.operation_var.get()
        for widget in (
            self.op_shift_frame,
            self.op_scale_frame,
            self.op_noise_frame,
            self.op_arithmetic_frame,
            self.op_filter_frame,
            self.op_hint_label,
        ):
            widget.pack_forget()

        # Hide the scalar entry unless its arithmetic mode is active.
        self.op_constant_frame.pack_forget()

        if operation == "Time Shifting":
            self.op_shift_frame.pack(fill="x")
        elif operation == "Amplitude Scaling":
            self.op_scale_frame.pack(fill="x")
        elif operation == "Noise Addition":
            self.op_noise_frame.pack(fill="x")
        elif operation in ("Addition", "Subtraction", "Multiplication"):
            self.op_arithmetic_frame.pack(fill="x")
            if self.operand_mode_var.get() == "Constant value":
                self.op_constant_frame.pack(fill="x")
                hint = (
                    "The numeric value is applied to every sample of the reference signal."
                )
            else:
                hint = "Uses the second input signal. Both sampling rates and lengths must match."
            self.op_hint_label.config(text=hint)
            self.op_hint_label.pack(fill="x", pady=(8, 0))
        elif operation == "Filtering":
            for frame in (self.op_cutoff_frame, self.op_band_frame, self.op_order_frame):
                frame.pack_forget()
            if self.filter_type_var.get() == "bandpass":
                self.op_band_frame.pack(fill="x")
            else:
                self.op_cutoff_frame.pack(fill="x")
            self.op_order_frame.pack(fill="x")
            self.op_filter_frame.pack(fill="x")
        else:
            if operation == "Signal Reversal":
                hint = "No parameters needed."
            elif operation == "Convolution":
                hint = "Requires the second input signal. The output length is N + M - 1."
            else:
                hint = "Select an operation to view its parameters."
            self.op_hint_label.config(text=hint)
            self.op_hint_label.pack(fill="x", pady=(8, 0))

    def _build_similarity_card(self, parent):
        _, body = self._sidebar_card(
            parent,
            "Similarity analysis",
            "Compare the active reference and second signals, regardless of their source.",
        )

        self._sidebar_combo(
            body,
            "Normalization",
            self.normalization_var,
            ["None", "zscore", "minmax", "peak"],
        )
        self._sidebar_button(
            body,
            "Analyze similarity",
            self.analyze_similarity,
            primary=True,
        )

        self.similarity_label = tk.Label(
            body,
            text="No similarity analysis yet.\nLoad or create a second signal, then analyze.",
            bg="#17283D",
            fg="#FFFFFF",
            font=(self.MONO_FONT, 8),
            justify="left",
            anchor="nw",
            padx=12,
            pady=12,
            wraplength=285,
        )
        self.similarity_label.pack(fill="x", pady=(9, 0))

        self._sidebar_button(
            body,
            "Copy similarity report",
            self.copy_similarity_report,
        )

    def copy_similarity_report(self):
        """Copy the complete similarity report to the clipboard."""
        report = self.similarity_label.cget("text")

        if "No similarity analysis yet" in report:
            messagebox.showwarning(
                "No report",
                "Run similarity analysis before copying.",
                parent=self.root,
            )
            return

        self.root.clipboard_clear()
        self.root.clipboard_append(report)
        self.root.update()
        self._set_status("Similarity report copied to clipboard.", "success")

    def _build_multi_compare_card(self, parent):
        _, body = self._sidebar_card(
            parent,
            "Multi-signal comparison",
            "Create controlled variants of the reference and compare them in one table.",
        )

        tk.Label(
            body,
            text="CANDIDATES TO INCLUDE",
            bg=self.COLORS["sidebar_card"],
            fg="#AFC0DA",
            font=(self.FONT, 7, "bold"),
        ).pack(anchor="w", pady=(2, 5))

        self._sidebar_check(body, "Current second signal", self.include_second_var)
        self._sidebar_check(body, "Shifted reference", self.include_shifted_var)
        self._sidebar_check(body, "Amplitude-scaled reference", self.include_scaled_var)
        self._sidebar_check(body, "Noisy reference", self.include_noisy_var)
        self._sidebar_check(body, "Low-pass filtered reference", self.include_filtered_var)

        row = tk.Frame(body, bg=self.COLORS["sidebar_card"])
        row.pack(fill="x")
        for column in (0, 1):
            row.grid_columnconfigure(column, weight=1, uniform="multi")
        self._mini_field(row, "Shift (samples)", self.multi_shift_var, 0, 0)
        self._mini_field(row, "Scale factor", self.multi_scale_var, 0, 1)

        self._sidebar_entry(body, "Noise standard deviation", self.multi_noise_var)
        self._sidebar_button(
            body,
            "Compare all selected signals",
            self.compare_all_signals,
            primary=True,
        )

    def _build_export_card(self, parent):
        """Present exports in clearly separated signal, visualization and report groups."""
        _, body = self._sidebar_card(parent, "Export", "Choose what you want to save.")
        C = self.COLORS

        def section_title(title):
            tk.Label(
                body,
                text=title.upper(),
                bg=C["sidebar_card"],
                fg="#AFC0DA",
                font=(self.FONT, 7, "bold"),
            ).pack(anchor="w", pady=(10, 5))

        def signal_export_row(label, kind):
            row = tk.Frame(body, bg=C["sidebar_card"])
            row.pack(fill="x", pady=2)
            row.grid_columnconfigure(0, weight=1)
            tk.Label(
                row,
                text=label,
                bg=C["sidebar_card"],
                fg="#E5ECF6",
                font=(self.FONT, 8),
                anchor="w",
            ).grid(row=0, column=0, sticky="w")
            for col, fmt in ((1, "csv"), (2, "mat")):
                ttk.Button(
                    row,
                    text=fmt.upper(),
                    width=5,
                    style="Sidebar.TButton",
                    command=lambda k=kind, f=fmt: self.export_signal(k, f),
                ).grid(row=0, column=col, padx=(4, 0))

        section_title("Signal data")
        signal_export_row("Reference signal", "reference")
        signal_export_row("Second signal", "second")

        ttk.Separator(body, orient="horizontal").pack(fill="x", pady=(10, 2))
        section_title("Visualization")
        self._sidebar_button(body, "Save active plot as PNG", self.export_current_plot)

        ttk.Separator(body, orient="horizontal").pack(fill="x", pady=(10, 2))
        section_title("Analysis results")
        self._sidebar_button(
            body,
            "Export comparison table as CSV",
            self.export_comparison_table,
        )

    def _set_status(self, message, kind="neutral"):
        color_map = {
            "neutral": (self.COLORS["muted"], "#E9EEF6"),
            "success": (self.COLORS["green"], self.COLORS["green_soft"]),
            "warning": (self.COLORS["orange"], self.COLORS["orange_soft"]),
            "error": (self.COLORS["red"], self.COLORS["red_soft"]),
        }
        foreground, background = color_map.get(kind, color_map["neutral"])
        if hasattr(self, "status_label"):
            self.status_label.config(text=message, fg=foreground, bg=background)
            self.status_label.master.config(bg=background)

    def _show_error(self, title, error):
        traceback.print_exc()
        self._set_status(f"{title}: {error}", "error")
        messagebox.showerror(title, str(error), parent=self.root)

    def _on_plot_tab_changed(self, _event=None):
        """Keep the plot toolbar and active tab state tidy."""
        selected = self.plot_notebook.select()
        if not selected:
            return
        tab_name = self.plot_notebook.tab(selected, "text")
        self._set_status(f"Viewing: {tab_name}", "neutral")

    def _safe_float(self, variable, label):
        try:
            value = float(variable.get())
        except (TypeError, ValueError):
            raise ValueError(f"{label} must be a valid number.")
        if not np.isfinite(value):
            raise ValueError(f"{label} must be finite.")
        return value

    def _safe_int(self, variable, label):
        try:
            return int(variable.get())
        except (TypeError, ValueError):
            raise ValueError(f"{label} must be a whole number.")

    # =========================================================
    # SIGNAL STATE MANAGEMENT
    # =========================================================

    def set_original_signal(
        self,
        time,
        signal_data,
        sampling_rate,
        signal_type,
        source,
    ):
        """Store a new reference signal and clear dependent old results."""
        time = np.asarray(time, dtype=float)
        signal_data = np.asarray(signal_data, dtype=float)

        if time.ndim != 1 or signal_data.ndim != 1:
            raise ValueError("Time and signal data must be one-dimensional.")
        if len(time) != len(signal_data) or len(signal_data) == 0:
            raise ValueError("Time and signal arrays must have the same non-zero length.")
        if not np.all(np.isfinite(time)) or not np.all(np.isfinite(signal_data)):
            raise ValueError("Signal data contains NaN or infinite values.")
        if not np.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("Sampling rate must be positive and finite.")

        self.original_time = time.copy()
        self.original_signal = signal_data.copy()
        self.original_sampling_rate = float(sampling_rate)
        self.current_signal_type = str(signal_type)
        self.current_source = str(source)

        self._reset_analysis_state()

        # Do not clear the second input when the reference is replaced.
        self.sampling_rate_var.set(f"{self.original_sampling_rate:g}")

        self._update_signal_summary()
        self._update_signal_information()
        self._update_signal_workspace_plot()
        self.update_plot()
        self._set_status(
            f"Reference loaded: {self.current_source} ({len(signal_data):,} samples)",
            "success",
        )

    def _update_signal_summary(self):
        if not hasattr(self, "info_label"):
            return

        info_parts = []
        if self.original_signal is not None:
            info_parts.append(
                f"Reference: {len(self.original_signal):,} samples at "
                f"{self.original_sampling_rate:g} Hz"
            )
        if self.second_signal is not None:
            info_parts.append(
                f"Second: {len(self.second_signal):,} samples at "
                f"{self.second_sampling_rate:g} Hz"
            )

        if info_parts:
            info = "  |  ".join(info_parts)
            self.workspace_state.config(
                text="●  SIGNAL(S) LOADED",
                bg=self.COLORS["green_soft"],
                fg=self.COLORS["green"],
            )
        else:
            info = "No signal loaded"
            self.workspace_state.config(
                text="●  WAITING FOR SIGNAL",
                bg=self.COLORS["orange_soft"],
                fg=self.COLORS["orange"],
            )
        self.info_label.config(text=info)

        if hasattr(self, "similarity_label") and not self.similarity_label.cget("text").startswith("SIMILARITY ANALYSIS"):
            for key in self.METRIC_KEYS:
                self.summary_values[key].config(text="—")

    def _update_signal_information(self):
        if not hasattr(self, "original_source_sidebar"):
            return

        if self.original_signal is None:
            self.original_source_sidebar.config(text="REFERENCE  •  No signal loaded")
        else:
            self.original_source_sidebar.config(
                text=(
                    f"REFERENCE  •  {self.current_source}\n"
                    f"{len(self.original_signal):,} samples  ·  "
                    f"{self.original_sampling_rate:g} Hz"
                )
            )

        if self.second_signal is None:
            self.second_signal_label.config(text="SECOND INPUT  •  Not loaded")
        else:
            self.second_signal_label.config(
                text=(
                    f"SECOND INPUT  •  {self.second_source}\n"
                    f"{len(self.second_signal):,} samples  ·  "
                    f"{self.second_sampling_rate:g} Hz"
                )
            )

    def _reset_analysis_state(self):
        """Invalidate results that may depend on either input signal."""
        self.comparison_results_df = None
        if hasattr(self, "similarity_label"):
            self.similarity_label.config(
                text="No similarity analysis yet.\nLoad or create a second signal, then analyze."
            )

    def set_second_signal(self, time, signal_data, sampling_rate, source):
        """Store or replace the second input independently of the reference."""
        time = np.asarray(time, dtype=float)
        signal_data = np.asarray(signal_data, dtype=float)

        if time.ndim != 1 or signal_data.ndim != 1:
            raise ValueError("Time and signal data must be one-dimensional.")
        if len(time) != len(signal_data) or len(signal_data) == 0:
            raise ValueError("Time and signal arrays must have the same non-zero length.")
        if not np.all(np.isfinite(time)) or not np.all(np.isfinite(signal_data)):
            raise ValueError("Signal data contains NaN or infinite values.")
        if not np.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("Sampling rate must be positive and finite.")

        self.second_time = time.copy()
        self.second_signal = signal_data.copy()
        self.second_sampling_rate = float(sampling_rate)
        self.second_source = str(source)

        self._reset_analysis_state()
        self._update_signal_summary()
        self._update_signal_information()
        self._update_signal_workspace_plot()
        self.update_plot()
        self._set_status(
            f"Second input ready: {self.second_source} ({len(signal_data):,} samples)",
            "success",
        )

    def clear_second_signal(self, update_status=True):
        self.second_signal = None
        self.second_sampling_rate = None
        self.second_source = None
        self.second_time = None

        self._reset_analysis_state()
        self._update_signal_summary()
        self._update_signal_information()
        self._update_signal_workspace_plot()
        self.update_plot()
        if update_status:
            self._set_status("Second input removed.", "neutral")

    def update_information(self):
        """Compatibility helper: refresh the signal summary and source card."""
        self._update_signal_summary()
        self._update_signal_information()

    # =========================================================
    # SIGNAL GENERATION AND IMPORT
    # =========================================================

    def generate_and_plot(self, target="reference"):
        """Generate a waveform and store it as the reference or second input."""
        try:
            target = str(target).lower()
            if target not in ("reference", "second"):
                raise ValueError("Target must be 'reference' or 'second'.")

            signal_type = self.signal_type_var.get()
            amplitude = self._safe_float(self.amplitude_var, "Amplitude")
            frequency = self._safe_float(self.frequency_var, "Frequency")
            sampling_rate = self._safe_float(self.sampling_rate_var, "Sampling rate")
            duration = self._safe_float(self.duration_var, "Duration")
            phase = self._safe_float(self.phase_var, "Phase")
            impulse_index = self._safe_int(self.impulse_index_var, "Impulse index")
            step_index = self._safe_int(self.step_index_var, "Step index")

            time_data, signal_data = generate_signal(
                signal_type=signal_type,
                amplitude=amplitude,
                frequency=frequency,
                sampling_rate=sampling_rate,
                duration=duration,
                phase=phase,
                impulse_index=impulse_index,
                step_index=step_index,
            )

            source = f"Generated {signal_type} wave"
            if target == "reference":
                self.set_original_signal(
                    time_data,
                    signal_data,
                    sampling_rate,
                    signal_type,
                    source,
                )
            else:
                self.set_second_signal(
                    time_data,
                    signal_data,
                    sampling_rate,
                    source,
                )

            self.plot_notebook.select(self.plot_tab_frames["Signal Workspace"])
        except Exception as error:
            self._show_error("Signal generation failed", error)

    def _choose_signal_file(self, title):
        return filedialog.askopenfilename(
            parent=self.root,
            title=title,
            filetypes=[
                ("Supported signal files", "*.csv *.txt *.wav"),
                ("CSV files", "*.csv"),
                ("Text files", "*.txt"),
                ("WAV audio files", "*.wav"),
                ("All files", "*.*"),
            ],
        )

    def _load_file_data(self, file_path, sampling_rate=None):
        extension = Path(file_path).suffix.lower()
        if extension in (".csv", ".txt"):
            if sampling_rate is None:
                sampling_rate = self._safe_float(
                    self.sampling_rate_var,
                    "Sampling rate",
                )
            fs = float(sampling_rate)
            if fs <= 0:
                raise ValueError("Sampling rate must be greater than zero.")
        else:
            # load_signal reads the embedded sample rate from WAV.
            fs = 1000.0

        return load_signal(
            file_path=file_path,
            sampling_rate=fs,
            column=0,
        )

    def import_signal(self):
        """Import or replace the reference input from a supported file."""
        file_path = self._choose_signal_file("Import reference signal")
        if not file_path:
            return

        try:
            # CSV/TXT use the sampling rate configured in the Generate tab;
            # WAV files use their embedded sample rate automatically.
            time_data, signal_data, actual_fs = self._load_file_data(file_path)
            self.set_original_signal(
                time_data,
                signal_data,
                actual_fs,
                "Imported",
                Path(file_path).name,
            )
            self.plot_notebook.select(self.plot_tab_frames["Signal Workspace"])
            messagebox.showinfo(
                "Import successful",
                (
                    f"Reference signal imported.\n\n"
                    f"File: {Path(file_path).name}\n"
                    f"Samples: {len(signal_data):,}\n"
                    f"Sampling rate: {actual_fs:g} Hz"
                ),
                parent=self.root,
            )
        except Exception as error:
            self._show_error("Reference import failed", error)

    def _ask_second_signal_sampling_rate(self):
        """Ask for the rate of a CSV/TXT second signal, using a useful default."""
        if self.original_sampling_rate is not None:
            default_rate = float(self.original_sampling_rate)
        else:
            # Before a reference exists, use the rate currently configured
            # in the Generate tab. Fall back to 1000 Hz if that field is invalid.
            try:
                default_rate = self._safe_float(
                    self.sampling_rate_var,
                    "Sampling rate",
                )
            except ValueError:
                default_rate = 1000.0

        sampling_rate = simpledialog.askfloat(
            "Second signal sampling rate",
            (
                "CSV/TXT files do not contain sampling-rate information.\n"
                "Enter the sampling rate of the second signal (Hz):"
            ),
            parent=self.root,
            initialvalue=default_rate,
            minvalue=0.000001,
        )
        if sampling_rate is None:
            return None
        if not np.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("Second signal sampling rate must be positive and finite.")
        return float(sampling_rate)

    def load_second_signal(self):
        """Import or replace the second input, even when no reference exists."""
        file_path = self._choose_signal_file("Import second signal")
        if not file_path:
            return

        try:
            second_fs = None
            if Path(file_path).suffix.lower() in (".csv", ".txt"):
                second_fs = self._ask_second_signal_sampling_rate()
                if second_fs is None:
                    self._set_status("Second signal import cancelled.", "neutral")
                    return

            time_data, signal_data, actual_fs = self._load_file_data(
                file_path,
                sampling_rate=second_fs,
            )
            self.set_second_signal(
                time_data,
                signal_data,
                actual_fs,
                Path(file_path).name,
            )
            self.plot_notebook.select(self.plot_tab_frames["Signal Workspace"])
            messagebox.showinfo(
                "Second signal imported",
                (
                    f"Second input is ready.\n\n"
                    f"File: {Path(file_path).name}\n"
                    f"Samples: {len(signal_data):,}\n"
                    f"Sampling rate: {actual_fs:g} Hz"
                ),
                parent=self.root,
            )
        except Exception as error:
            self._show_error("Second signal import failed", error)

    # =========================================================
    # SIGNAL OPERATIONS
    # =========================================================

    def apply_selected_operation(self):
        if self.original_signal is None:
            messagebox.showwarning(
                "No reference signal",
                "Generate or import a reference signal first.",
                parent=self.root,
            )
            return

        try:
            operation = self.operation_var.get()
            x = self.original_signal.copy()
            fs = self.original_sampling_rate

            if operation == "Time Shifting":
                result = shift_signal(x, self._safe_int(self.shift_var, "Shift"))

            elif operation == "Signal Reversal":
                result = reverse_signal(x)

            elif operation == "Amplitude Scaling":
                result = scale_signal(
                    x,
                    self._safe_float(self.scale_var, "Scale factor"),
                )

            elif operation in ("Addition", "Subtraction", "Multiplication", "Convolution"):
                use_constant = (
                    operation in ("Addition", "Subtraction", "Multiplication")
                    and self.operand_mode_var.get() == "Constant value"
                )

                if use_constant:
                    value = self._safe_float(self.operand_value_var, "Numeric value")
                    if operation == "Addition":
                        result = add_constant(x, value)
                    elif operation == "Subtraction":
                        result = subtract_constant(x, value)
                    else:
                        result = multiply_by_constant(x, value)
                else:
                    if self.second_signal is None:
                        raise ValueError(
                            "This operation requires a second input. "
                            "Generate or import the second signal first."
                        )

                    if not np.isclose(fs, self.second_sampling_rate):
                        raise ValueError(
                            "The reference and second input have different sampling rates. "
                            "Use signals with matching sampling rates for this operation."
                        )

                    y = self.second_signal.copy()
                    if operation == "Addition":
                        result = add_signals(x, y)
                    elif operation == "Subtraction":
                        result = subtract_signals(x, y)
                    elif operation == "Multiplication":
                        result = multiply_signals(x, y)
                    else:
                        result = convolve_signals(x, y)

            elif operation == "Noise Addition":
                result = add_noise(
                    x,
                    self._safe_float(self.noise_var, "Noise standard deviation"),
                )

            elif operation == "Filtering":
                filter_type = self.filter_type_var.get()
                method = self.filter_method_var.get()
                order = self._safe_int(self.filter_order_var, "Filter order")

                if filter_type == "bandpass":
                    cutoff = (
                        self._safe_float(self.low_cutoff_var, "Lower cutoff"),
                        self._safe_float(self.high_cutoff_var, "Upper cutoff"),
                    )
                else:
                    cutoff = self._safe_float(self.cutoff_var, "Cutoff frequency")

                result = apply_filter(
                    x,
                    sampling_rate=fs,
                    filter_type=filter_type,
                    cutoff=cutoff,
                    method=method,
                    order=order,
                )
            else:
                raise ValueError(f"Unsupported operation: {operation}")

            result = np.asarray(result, dtype=float)
            if result.ndim != 1 or result.size == 0:
                raise ValueError("The operation returned an empty or invalid signal.")
            if not np.all(np.isfinite(result)):
                raise ValueError("The result contains NaN or infinite values.")

            result_time = np.arange(len(result), dtype=float) / fs
            self.set_second_signal(
                result_time,
                result,
                fs,
                f"Operated: {operation}",
            )

            self.plot_notebook.select(self.plot_tab_frames["Waveform Comparison"])
            self._set_status(
                f"{operation} completed — second signal replaced with {len(result):,} output samples.",
                "success",
            )

        except Exception as error:
            self._show_error("Operation failed", error)

    def _update_signal_workspace_plot(self):
        if not hasattr(self, "signal_workspace_plot"):
            return

        C = self.COLORS
        series = []  # (label, time, data, colour)

        if self.original_signal is not None:
            fs = self.original_sampling_rate
            series.append((
                f"Reference · {self.current_source}",
                np.arange(len(self.original_signal)) / fs,
                self.original_signal,
                C["plot_blue"],
            ))
        if self.second_signal is not None:
            fs2 = self.second_sampling_rate
            series.append((
                f"Second · {self.second_source}",
                np.arange(len(self.second_signal)) / fs2,
                self.second_signal,
                C["plot_teal"],
            ))

        figure = Figure(figsize=(9, 5.5), dpi=100, facecolor="#FFFFFF")

        if not series:
            axis = figure.add_subplot(111)
            axis.axis("off")
            axis.text(
                0.5, 0.5, "Generate or import a signal to begin",
                ha="center", va="center", transform=axis.transAxes,
                color=C["muted"], fontsize=12,
            )
        elif len(series) == 1 or self.view_mode_var.get() == "Overlaid":
            axis = figure.add_subplot(111)
            for label, t, y, color in series:
                axis.plot(t, y, color=color, linewidth=1.8, label=label)
            axis.set_xlabel("Time (seconds)")
            axis.set_ylabel("Amplitude")
            if len(series) > 1:
                axis.set_title("Active signals overlaid")
                axis.legend(loc="upper right")
            else:
                axis.set_title(series[0][0])
        else:
            axes = np.atleast_1d(figure.subplots(len(series), 1, sharex=True))
            for axis, (label, t, y, color) in zip(axes, series):
                axis.plot(t, y, color=color, linewidth=1.8)
                axis.set_title(label, loc="left", fontsize=11)
                axis.set_ylabel("Amplitude")
            axes[-1].set_xlabel("Time (seconds)")

        figure.tight_layout(pad=1.2)
        self._embed_figure(
            figure,
            self.signal_workspace_plot,
            "Signal Workspace",
            show_toolbar=True,
        )

    def _style_figure(self, figure):
        figure.set_facecolor("#FFFFFF")
        for axis in figure.axes:
            axis.set_facecolor("#FFFFFF")
            axis.grid(True, color=self.COLORS["plot_grid"], linewidth=0.7, alpha=0.9)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.spines["left"].set_color("#D7DEE9")
            axis.spines["bottom"].set_color("#D7DEE9")
            axis.tick_params(
                colors="#263449",
                labelsize=10,
                width=1.1,
                length=4,
            )

            axis.xaxis.label.set_fontsize(11)
            axis.yaxis.label.set_fontsize(11)
            axis.title.set_fontsize(13)
            axis.xaxis.label.set_color("#5F6B7A")
            axis.yaxis.label.set_color("#5F6B7A")
            axis.title.set_color(self.COLORS["ink"])

            # Make plotted waveforms thicker.
            for line in axis.lines:
                line.set_linewidth(max(line.get_linewidth(), 2.0))

            legend = axis.get_legend()
            if legend is not None:
                for text in legend.get_texts():
                    text.set_fontsize(10)
                if legend.get_title():
                    legend.get_title().set_fontsize(10)
                legend.get_frame().set_facecolor("#FFFFFF")
                legend.get_frame().set_edgecolor("#E4E9F1")
                legend.get_frame().set_alpha(0.95)

    def _embed_figure(self, figure, parent, key, show_toolbar=False):
        """Embed a Matplotlib figure and retain it for image export."""
        self._style_figure(figure)

        # Apply vertical waveform magnification.
        zoom = self.waveform_zoom_var.get()
        waveform_tabs = [
            "Signal Workspace",
            "Waveform Comparison",
            "Overlaid Signals",
            "Residual",
        ]

        if key in waveform_tabs and zoom > 1.0:
            for axis in figure.axes:
                ymin, ymax = axis.get_ylim()
                center = (ymin + ymax) / 2
                half_range = (ymax - ymin) / (2 * zoom)
                axis.set_ylim(center - half_range, center + half_range)

        for child in parent.winfo_children():
            child.destroy()

        wrapper = tk.Frame(parent, bg="#FFFFFF")
        wrapper.pack(fill="both", expand=True)

        canvas = FigureCanvasTkAgg(figure, master=wrapper)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        if show_toolbar:
            toolbar_frame = tk.Frame(wrapper, bg="#FFFFFF")
            toolbar_frame.pack(fill="x")
            toolbar = NavigationToolbar2Tk(canvas, toolbar_frame, pack_toolbar=False)
            toolbar.update()
            toolbar.pack(side=tk.LEFT, fill="x")

        self.plot_figures[key] = figure
        self.plot_canvases[key] = canvas
        return canvas

    def _render_figure_in_tab(self, tab_name, figure):
        tab = self.plot_tab_frames[tab_name]
        self._embed_figure(figure, tab, tab_name, show_toolbar=True)

    def _render_message_in_tab(self, tab_name, message):
        figure = Figure(figsize=(8, 4.5), dpi=100, facecolor="#FFFFFF")
        axis = figure.add_subplot(111)
        axis.axis("off")
        axis.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            wrap=True,
            transform=axis.transAxes,
            fontsize=10,
            color=self.COLORS["muted"],
        )
        figure.tight_layout()
        self._render_figure_in_tab(tab_name, figure)

    def _render_fft_comparison(self):
        figure = Figure(figsize=(8, 4.5), dpi=100, facecolor="#FFFFFF")
        axis = figure.add_subplot(111)
        nyquist_limits = []

        frequencies, magnitude = calculate_fft_spectrum(
            self.original_signal,
            self.original_sampling_rate,
        )
        axis.plot(
            frequencies,
            magnitude,
            color=self.COLORS["plot_blue"],
            linewidth=1.4,
            label="Reference",
        )
        nyquist_limits.append(self.original_sampling_rate / 2)

        if self.second_signal is not None:
            second_frequencies, second_magnitude = calculate_fft_spectrum(
                self.second_signal,
                self.second_sampling_rate,
            )
            axis.plot(
                second_frequencies,
                second_magnitude,
                color=self.COLORS["plot_teal"],
                linewidth=1.3,
                linestyle="--",
                label="Second signal",
            )
            nyquist_limits.append(self.second_sampling_rate / 2)

        axis.set_title("One-sided FFT magnitude spectrum", fontsize=11, fontweight="bold")
        axis.set_xlabel("Frequency (Hz)")
        axis.set_ylabel("Magnitude")
        axis.set_xlim(0, max(nyquist_limits))
        axis.legend(loc="best", frameon=True)
        figure.tight_layout()
        self._render_figure_in_tab("FFT Spectrum", figure)

    def update_plot(self):
        if self.original_signal is None:
            for tab_name in self.tab_names:
                if tab_name in ("Signal Workspace", "Multi-Signal Comparison"):
                    continue
                self._render_message_in_tab(
                    tab_name,
                    "Generate or import a reference signal to display this analysis.",
                )
            self._update_signal_workspace_plot()
            return

        reference = self.original_signal
        fs = self.original_sampling_rate
        second = self.second_signal

        if second is None:
            figure = Figure(figsize=(8, 4.5), dpi=100, facecolor="#FFFFFF")
            axis = figure.add_subplot(111)
            time_data = np.arange(len(reference)) / fs
            axis.plot(time_data, reference, color=self.COLORS["plot_blue"], linewidth=1.5, label="Reference")
            axis.set_title("Reference signal")
            axis.set_xlabel("Time (seconds)")
            axis.set_ylabel("Amplitude")
            axis.legend(loc="best")
            figure.tight_layout()
            self._render_figure_in_tab("Waveform Comparison", figure)
            self._render_message_in_tab("Overlaid Signals", "Load or generate a second signal to compare both inputs.")
            self._render_message_in_tab("Residual", "A second signal is required to calculate the residual.")
            self._render_message_in_tab("Correlation vs Lag", "A second signal is required to calculate correlation versus lag.")
        else:
            try:
                figure = plot_waveform_comparison(
                    reference,
                    second,
                    fs,
                    reference_label="Reference signal",
                    candidate_label="Second signal",
                    candidate_sampling_rate=self.second_sampling_rate,
                )
                self._render_figure_in_tab("Waveform Comparison", figure)
            except Exception as error:
                self._render_message_in_tab("Waveform Comparison", f"Could not create waveform comparison:\n{error}")

            try:
                figure = plot_overlaid_signals(
                    reference,
                    second,
                    fs,
                    reference_label="Reference signal",
                    candidate_label="Second signal",
                    candidate_sampling_rate=self.second_sampling_rate,
                )
                self._render_figure_in_tab("Overlaid Signals", figure)
            except Exception as error:
                self._render_message_in_tab("Overlaid Signals", f"Could not create overlaid plot:\n{error}")

            try:
                comparison_reference, comparison_second, comparison_fs, _ = (
                    self._prepare_comparison_pair()
                )
            except ValueError as error:
                self._render_message_in_tab("Residual", str(error))
                self._render_message_in_tab("Correlation vs Lag", str(error))
            else:
                if len(comparison_reference) != len(comparison_second):
                    self._render_message_in_tab(
                        "Residual",
                        "Residual is unavailable because the active signals have different lengths.\n\nResidual = Reference − Second signal",
                    )
                else:
                    try:
                        figure = plot_residual_signal(
                            comparison_reference,
                            comparison_second,
                            comparison_fs,
                            reference_label="Reference",
                            candidate_label="Second",
                        )
                        self._render_figure_in_tab("Residual", figure)
                    except Exception as error:
                        self._render_message_in_tab("Residual", f"Residual plot error:\n{error}")

                try:
                    figure = plot_correlation_vs_lag(
                        comparison_reference,
                        comparison_second,
                        comparison_fs,
                        show_estimated_lag=True,
                    )
                    self._render_figure_in_tab("Correlation vs Lag", figure)
                except Exception as error:
                    self._render_message_in_tab("Correlation vs Lag", f"Correlation plot error:\n{error}")

        try:
            self._render_fft_comparison()
        except Exception as error:
            self._render_message_in_tab("FFT Spectrum", f"FFT calculation error:\n{error}")

        self._update_signal_workspace_plot()

    def _prepare_comparison_pair(self):
        """Return the active pair on a common sampling grid when necessary.

        The reference sampling rate is used as the comparison rate. If the
        second signal has a different rate, it is linearly interpolated over
        the shared time interval. The stored source signals are never changed.
        """
        if self.original_signal is None or self.second_signal is None:
            raise ValueError("Both reference and second signals are required.")

        reference = np.asarray(self.original_signal, dtype=float)
        second = np.asarray(self.second_signal, dtype=float)
        reference_fs = float(self.original_sampling_rate)
        second_fs = float(self.second_sampling_rate)

        if np.isclose(reference_fs, second_fs):
            return reference.copy(), second.copy(), reference_fs, False

        if len(reference) < 2 or len(second) < 2:
            raise ValueError("At least two samples per signal are needed for resampling.")

        ratio = Fraction(reference_fs / second_fs).limit_denominator(10000)
        resampled_values = resample_poly(
            second,
            up=ratio.numerator,
            down=ratio.denominator,
        )
        effective_second_fs = second_fs * ratio.numerator / ratio.denominator

        reference_end = (len(reference) - 1) / reference_fs
        second_end = (len(second) - 1) / second_fs
        resampled_end = (len(resampled_values) - 1) / effective_second_fs
        common_end = min(reference_end, second_end, resampled_end)
        common_count = int(np.floor(common_end * reference_fs)) + 1

        if common_count < 2:
            raise ValueError("The signals do not have enough shared duration to compare.")

        common_time = np.arange(common_count, dtype=float) / reference_fs
        resampled_time = np.arange(len(resampled_values), dtype=float) / effective_second_fs
        resampled_second = np.interp(common_time, resampled_time, resampled_values)

        return reference[:common_count].copy(), resampled_second, reference_fs, True

    def analyze_similarity(self):
        if self.original_signal is None:
            messagebox.showwarning(
                "Reference required",
                "Generate or import a reference signal first.",
                parent=self.root,
            )
            return

        if self.second_signal is None:
            messagebox.showwarning(
                "Second signal required",
                "Generate or import a second signal, or apply an operation to create one.",
                parent=self.root,
            )
            return

        try:
            reference, candidate, fs, was_resampled = self._prepare_comparison_pair()
            normalization = self.normalization_var.get()
            if normalization == "None":
                normalization = None

            lag_info = estimate_lag(
                reference,
                candidate,
                sampling_rate=fs,
            )

            lines = [
                "SIMILARITY ANALYSIS",
                "────────────────────────",
                f"Reference source  : {self.current_source}",
                f"Second source     : {self.second_source}",
                f"Reference samples : {len(self.original_signal):,}",
                f"Second samples    : {len(self.second_signal):,}",
                f"Comparison samples: {len(candidate):,}",
                f"Comparison rate   : {fs:g} Hz",
                f"Normalization     : {normalization or 'None'}",
                "",
                "ALIGNMENT",
                f"Correction lag    : {lag_info['lag_samples']} samples",
                f"Correction time   : {lag_info['lag_seconds']:.6f} s",
                f"Peak correlation  : {lag_info['peak_correlation']:.6f}",
            ]

            if was_resampled:
                lines.append("Second signal resampled to the reference time grid for comparison.")

            metric_names = [
                "MSE",
                "RMSE",
                "MAE",
                "Pearson",
                "Cosine Similarity",
                "SNR (dB)",
            ]

            if len(reference) == len(candidate):
                comparison = compare_before_after_alignment(
                    reference,
                    candidate,
                    sampling_rate=fs,
                    normalization=normalization,
                )
                before = comparison["before_alignment"]
                after = comparison["after_alignment"]
            else:
                # For unequal lengths, compare the common starting interval
                # before alignment, then compare the overlap selected by the
                # estimated lag after alignment.
                common_length = min(len(reference), len(candidate))
                before = compare_signals(
                    reference[:common_length],
                    candidate[:common_length],
                    normalization=normalization,
                )

                lag = lag_info["lag_samples"]
                reference_start = max(0, lag)
                reference_end = min(len(reference), len(candidate) + lag)
                candidate_start = reference_start - lag
                candidate_end = reference_end - lag

                aligned_reference = reference[reference_start:reference_end]
                aligned_candidate = candidate[candidate_start:candidate_end]
                if len(aligned_reference) < 2 or len(aligned_reference) != len(aligned_candidate):
                    raise ValueError("Not enough overlapping samples remain after lag alignment.")

                after = compare_signals(
                    aligned_reference,
                    aligned_candidate,
                    normalization=normalization,
                )
                lines.extend([
                    "",
                    "Unequal-length signals: before metrics use the common starting interval;",
                    "after metrics use the lag-aligned overlapping interval.",
                ])

            lines.extend(["", "BEFORE ALIGNMENT", "────────────────────────"])
            for metric in metric_names:
                lines.append(f"{metric:<21} {before[metric]:.6g}")

            lines.extend(["", "AFTER ALIGNMENT", "────────────────────────"])
            for metric in metric_names:
                lines.append(f"{metric:<21} {after[metric]:.6g}")

            self.similarity_label.config(text="\n".join(lines))
            self._update_metric_tiles(lag_info, after)
            self.plot_notebook.select(self.plot_tab_frames["Correlation vs Lag"])
            self._set_status("Similarity analysis completed on the active signals.", "success")

        except Exception as error:
            self._show_error("Similarity analysis failed", error)

    def compare_all_signals(self):
        if self.original_signal is None:
            messagebox.showwarning(
                "Reference required",
                "Generate or import a reference signal first.",
                parent=self.root,
            )
            return

        try:
            reference = self.original_signal.copy()
            fs = self.original_sampling_rate

            shift_amount = self._safe_int(self.multi_shift_var, "Candidate shift")
            scale_factor = self._safe_float(self.multi_scale_var, "Candidate scale")
            noise_std = self._safe_float(self.multi_noise_var, "Candidate noise")
            if noise_std < 0:
                raise ValueError("Candidate noise standard deviation cannot be negative.")

            candidates = {}
            skipped = []

            if self.include_second_var.get():
                if self.second_signal is None:
                    skipped.append("Second signal: no second input is loaded.")
                elif not np.isclose(self.second_sampling_rate, fs):
                    skipped.append("Second signal: sampling rate differs from reference.")
                elif len(self.second_signal) != len(reference):
                    skipped.append("Second signal: length differs from reference.")
                else:
                    candidates["Second Signal"] = self.second_signal.copy()

            if self.include_shifted_var.get():
                candidates["Shifted Signal"] = shift_signal(reference, shift_amount)

            if self.include_scaled_var.get():
                candidates["Scaled Signal"] = scale_signal(reference, scale_factor)

            if self.include_noisy_var.get():
                candidates["Noisy Signal"] = add_noise(
                    reference,
                    noise_std,
                    random_state=42,
                )

            if self.include_filtered_var.get():
                try:
                    candidates["Filtered Signal"] = apply_filter(
                        reference,
                        sampling_rate=fs,
                        filter_type="lowpass",
                        cutoff=0.2 * fs,
                        method="IIR",
                        order=4,
                    )
                except Exception as error:
                    skipped.append(f"Filtered: {error}")

            valid_candidates = {}
            for name, data in candidates.items():
                data = np.asarray(data, dtype=float)
                if data.ndim != 1 or len(data) != len(reference):
                    skipped.append(f"{name}: incompatible shape.")
                elif not np.all(np.isfinite(data)):
                    skipped.append(f"{name}: contains non-finite values.")
                else:
                    valid_candidates[name] = data.copy()

            if not valid_candidates:
                details = "\n".join(skipped) if skipped else "Select at least one candidate."
                raise ValueError(f"No valid candidate signals are available.\n{details}")

            normalization = self.normalization_var.get()
            if normalization == "None":
                normalization = None

            results_df = compare_multiple_signals(
                reference=reference,
                candidates=valid_candidates,
                sampling_rate=fs,
                normalization=normalization,
            )
            if not isinstance(results_df, pd.DataFrame):
                results_df = pd.DataFrame(results_df)
            if results_df.empty:
                raise ValueError("The comparison function returned an empty result.")

            self.comparison_results_df = results_df.copy()
            self._populate_comparison_table(results_df)

            status = (
                f"Comparison completed: {len(valid_candidates)} candidate(s). "
                f"Normalization: {normalization or 'None'}."
            )
            if skipped:
                status += "\nNot included: " + " | ".join(skipped)

            self.comparison_status_label.config(text=status)
            self.plot_notebook.select(self.plot_tab_frames["Multi-Signal Comparison"])
            self._set_status(
                f"Compared {len(valid_candidates)} candidate signals.",
                "success",
            )

        except Exception as error:
            self._show_error("Multi-signal comparison failed", error)

    def _populate_comparison_table(self, dataframe):
        for child in self.comparison_table_container.winfo_children():
            child.destroy()

        display_df = dataframe.copy()
        if not isinstance(display_df.index, pd.RangeIndex):
            display_df = display_df.reset_index()

        columns = [str(column) for column in display_df.columns]

        wrapper = tk.Frame(
            self.comparison_table_container,
            bg=self.COLORS["surface"],
        )
        wrapper.pack(fill="both", expand=True)

        tree = ttk.Treeview(wrapper, columns=columns, show="headings")

        vertical = ttk.Scrollbar(wrapper, orient="vertical", command=tree.yview)
        horizontal = ttk.Scrollbar(wrapper, orient="horizontal", command=tree.xview)
        tree.configure(
            yscrollcommand=vertical.set,
            xscrollcommand=horizontal.set,
        )

        wrapper.grid_rowconfigure(0, weight=1)
        wrapper.grid_columnconfigure(0, weight=1)
        tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")

        for column in columns:
            tree.heading(column, text=column)
            tree.column(
                column,
                width=max(125, min(210, len(column) * 11 + 35)),
                minwidth=100,
                anchor="center",
                stretch=True,
            )

        for index, (_, row) in enumerate(display_df.iterrows()):
            values = []
            for value in row:
                try:
                    if pd.isna(value):
                        values.append("N/A")
                        continue
                except (TypeError, ValueError):
                    pass

                if isinstance(value, (float, np.floating)):
                    values.append(f"{value:.6g}")
                else:
                    values.append(str(value))

            tree.insert(
                "",
                tk.END,
                values=values,
                tags=("even" if index % 2 == 0 else "odd",),
            )

        tree.tag_configure("even", background="#FFFFFF")
        tree.tag_configure("odd", background="#F7F9FC")
        self.comparison_tree = tree

        # Ctrl+C copies the selected comparison rows.
        tree.bind("<Control-c>", self.copy_comparison_rows)
        tree.bind("<Control-C>", self.copy_comparison_rows)

    def copy_comparison_rows(self, event=None):
        """Copy selected table rows, or the entire table if nothing is selected."""
        tree = self.comparison_tree
        if tree is None:
            return "break"

        columns = tree["columns"]
        selected = tree.selection()
        if not selected:
            selected = tree.get_children()
        if not selected:
            return "break"

        rows = ["\t".join(str(column) for column in columns)]
        for item in selected:
            values = tree.item(item, "values")
            rows.append("\t".join(str(value) for value in values))

        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(rows))
        self.root.update()

        self._set_status(f"Copied {len(selected)} comparison row(s).", "success")
        return "break"

    # =========================================================
    # EXPORTS
    # =========================================================

    def export_signal(self, signal_kind, file_format):
        if signal_kind in ("reference", "original"):
            time_data = self.original_time
            signal_data = self.original_signal
            sampling_rate = self.original_sampling_rate
            default_name = "reference_signal"
            display_name = "reference"
        elif signal_kind == "second":
            time_data = self.second_time
            signal_data = self.second_signal
            sampling_rate = self.second_sampling_rate
            default_name = "second_signal"
            display_name = "second"
        else:
            messagebox.showerror(
                "Export error",
                "Unknown signal selection.",
                parent=self.root,
            )
            return

        if signal_data is None or time_data is None:
            messagebox.showwarning(
                "Signal unavailable",
                f"There is no {display_name} signal to export.",
                parent=self.root,
            )
            return

        if file_format == "csv":
            file_path = filedialog.asksaveasfilename(
                parent=self.root,
                title=f"Export {display_name} signal as CSV",
                defaultextension=".csv",
                initialfile=f"{default_name}.csv",
                filetypes=[("CSV files", "*.csv")],
            )
        elif file_format == "mat":
            file_path = filedialog.asksaveasfilename(
                parent=self.root,
                title=f"Export {display_name} signal as MAT",
                defaultextension=".mat",
                initialfile=f"{default_name}.mat",
                filetypes=[("MAT files", "*.mat")],
            )
        else:
            messagebox.showerror(
                "Export error",
                "Unsupported signal format.",
                parent=self.root,
            )
            return

        if not file_path:
            return

        try:
            if file_format == "csv":
                saved_path = save_signal_csv(
                    file_path,
                    time_data,
                    signal_data,
                    signal_name=default_name,
                )
            else:
                saved_path = save_signal_mat(
                    file_path,
                    time_data,
                    signal_data,
                    signal_name=default_name,
                    sampling_rate=sampling_rate,
                )

            self._set_status(f"Exported {default_name} to {saved_path}", "success")
            messagebox.showinfo(
                "Export complete",
                f"Signal exported successfully:\n{saved_path}",
                parent=self.root,
            )
        except Exception as error:
            self._show_error("Signal export failed", error)

    def export_current_plot(self):
        selected_tab = self.plot_notebook.select()
        if not selected_tab:
            messagebox.showwarning(
                "No active plot",
                "Select a visualization tab first.",
                parent=self.root,
            )
            return

        tab_name = self.plot_notebook.tab(selected_tab, "text")
        figure = self.plot_figures.get(tab_name)

        if figure is None:
            messagebox.showwarning(
                "Plot unavailable",
                "There is no Matplotlib figure available in the selected tab.",
                parent=self.root,
            )
            return

        safe_name = tab_name.lower().replace(" ", "_").replace("/", "_")
        file_path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save active visualization",
            defaultextension=".png",
            initialfile=f"{safe_name}.png",
            filetypes=[("PNG images", "*.png")],
        )
        if not file_path:
            return

        try:
            saved_path = save_plot_image(file_path, figure, dpi=300)
            self._set_status(f"Plot saved: {saved_path}", "success")
            messagebox.showinfo(
                "Plot saved",
                f"Visualization saved successfully:\n{saved_path}",
                parent=self.root,
            )
        except Exception as error:
            self._show_error("Plot export failed", error)

    def export_comparison_table(self):
        if self.comparison_results_df is None:
            messagebox.showwarning(
                "No comparison results",
                "Run Compare all selected signals before exporting the table.",
                parent=self.root,
            )
            return

        file_path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export multi-signal comparison",
            defaultextension=".csv",
            initialfile="multi_signal_comparison.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not file_path:
            return

        try:
            saved_path = save_comparison_csv(
                file_path,
                self.comparison_results_df,
            )
            self._set_status(f"Comparison table exported: {saved_path}", "success")
            messagebox.showinfo(
                "Comparison exported",
                f"Comparison table saved successfully:\n{saved_path}",
                parent=self.root,
            )
        except Exception as error:
            self._show_error("Comparison export failed", error)


# =============================================================
# APPLICATION ENTRY POINT
# =============================================================

def main():
    root = tk.Tk()
    app = SignalVisualizerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
