"""GUI panel for step 5: MSE matching by detected stator ID.

Bo cuc: anh ghep mau|test o khung anh chinh (trai-tren), do thi so khop o trai-duoi,
cot phai la thong tin mau in dam + bang ket qua so khop tich luy. Moi lan Run them
mot dong test de nhin tong quat goc cua tat ca stator.
"""

import io
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    DEFAULT_ROI_PARAMS,
    INPUT_DIR,
    OUTPUT_DIR,
    ROI_PRESET_PATH,
    TEMPLATE_DATA_PATH,
)
from src.io_utils import read_image, write_image
from src.pipeline_runner import run_step_matching
from src.preset_store import load_preset, load_radial_signature_preset
from src.roi_extractor import build_roi_item_from_image
from src.template_builder import load_template_bundle
from src.visualization import make_pair_view, normalize_display_angle_deg

from .common_widgets import ImageViewer, ResultTable, StepPanelBase
from .preset_dialogs import ask_load_json_path, ask_save_image_path


def _match_figure(
    mse_curve,
    template_raw,
    current_raw,
    hough_radius,
    refined_angle_deg,
    min_error,
):
    """Render the styled MSE plot for tab 5."""
    curve = np.asarray(mse_curve, dtype=float)
    template_raw = np.asarray(template_raw, dtype=float)
    current_raw = np.asarray(current_raw, dtype=float)
    alpha_deg = np.linspace(0.0, 360.0, num=len(template_raw), endpoint=False)
    shift_deg = np.linspace(0.0, 360.0, num=len(curve), endpoint=False)
    theta = float(refined_angle_deg) % 360.0

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(9.8, 7.2),
        dpi=140,
        gridspec_kw={"height_ratios": [1.18, 0.92]},
    )

    axes[0].plot(
        alpha_deg,
        template_raw,
        color="#1d4ed8",
        linewidth=2.1,
        label=r"$R_{ref}(\alpha)$",
        zorder=3,
    )
    axes[0].plot(
        alpha_deg,
        current_raw,
        color="#ff1f1f",
        linewidth=1.7,
        alpha=0.95,
        label=r"$R_{cur}(\alpha)$",
        zorder=2,
    )
    if hough_radius is not None and float(hough_radius) > 0:
        axes[0].axhline(
            float(hough_radius),
            color="#f59e0b",
            linewidth=1.4,
            linestyle="--",
            label="Bán kính Hough",
            zorder=1,
        )
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=False, ncol=1)
    axes[0].set_title("Bán kính $R$ theo góc $\\alpha$", fontsize=14, fontweight="bold", pad=12)
    axes[0].set_ylabel("Bán kính $R$ (pixel)", fontsize=11)
    axes[0].set_xlabel("Góc $\\alpha$ (°)", fontsize=11)
    axes[0].set_xlim(-10, 370)
    axes[0].grid(True, color="#cbd5e1", linestyle="--", linewidth=0.7, alpha=0.7)

    axes[1].plot(shift_deg, curve, color="#111111", linewidth=1.25)
    ymin = float(min_error)
    curve_max = float(curve.max())
    curve_span = max(curve_max - ymin, 1e-6)
    y_top = max(curve_max + curve_span * 0.12, ymin + 0.012)
    arrow_len = min(max(curve_span * 0.42, 0.007), max(y_top - ymin - 0.003, 0.004))
    arrow_top_y = ymin + arrow_len
    text_y = min(arrow_top_y + max(curve_span * 0.05, 0.0025), y_top - 0.0015)
    axes[1].scatter([theta], [ymin], color="#ff1f1f", s=28, zorder=3)
    axes[1].annotate(
        "",
        xy=(theta, ymin),
        xytext=(theta, arrow_top_y),
        annotation_clip=True,
        arrowprops=dict(arrowstyle="-|>", color="#ff1f1f", lw=1.0, shrinkA=0, shrinkB=4),
    )
    axes[1].text(
        theta,
        text_y,
        r"$E_{min} = E(\theta)$",
        color="#ff1f1f",
        fontsize=11,
        ha="center",
        va="bottom",
        clip_on=True,
    )
    axes[1].text(
        theta,
        -0.11,
        r"$\theta$",
        color="#ff1f1f",
        ha="center",
        va="top",
        fontsize=12,
        transform=axes[1].get_xaxis_transform(),
        clip_on=False,
    )
    axes[1].set_title("Đồ thị sai số $E(\\Delta\\theta)$ theo góc dịch", fontsize=14, fontweight="bold", pad=12)
    axes[1].set_ylabel(r"$E(\Delta\theta)$", fontsize=11)
    axes[1].set_xlabel("Góc dịch $\\Delta\\theta$ (°)", fontsize=11)
    axes[1].set_xlim(-10, 370)
    axes[1].set_ylim(bottom=0.0, top=y_top)
    axes[1].grid(True, color="#cbd5e1", linestyle="--", linewidth=0.7, alpha=0.7)

    for axis in axes:
        axis.tick_params(labelsize=10)
        for spine in axis.spines.values():
            spine.set_linewidth(0.8)
            spine.set_color("#374151")

    figure.subplots_adjust(left=0.10, right=0.985, top=0.94, bottom=0.11, hspace=0.40)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    plt.close(figure)
    return cv2.imdecode(np.frombuffer(buffer.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)


class MatchingStepPanel(StepPanelBase):
    """Match one detected stator ID against the saved 0-degree template."""

    def __init__(self, master, app):
        super().__init__(master, app, [], {})
        self.template_data = None
        self.template_roi_image = None
        self._result_rows = {}
        self.plot_image = None
        self._plot_zoom_window = None
        self._plot_zoom_viewer = None

        self.roi_path_var = tk.StringVar()
        self.roi_id_var = tk.StringVar()
        ttk.Label(self.toolbar, text="Stator ID").pack(side="left")
        self.roi_combo = ttk.Combobox(self.toolbar, textvariable=self.roi_id_var, state="readonly", width=8)
        self.roi_combo.pack(side="left", padx=(2, 8))
        ttk.Label(self.toolbar, text="hoac file").pack(side="left")
        ttk.Entry(self.toolbar, textvariable=self.roi_path_var, width=24).pack(
            side="left", padx=6, fill="x", expand=True
        )
        ttk.Button(self.toolbar, text="Chon ROI", command=self.choose_roi).pack(side="left", padx=3)
        ttk.Button(self.toolbar, text="Load Template", command=self.load_template).pack(side="left", padx=3)
        ttk.Button(self.toolbar, text="Load Template File...", command=self.load_template_file).pack(
            side="left", padx=3
        )
        ttk.Button(self.toolbar, text="Run", command=self.run_step, style="Accent.TButton").pack(
            side="left", padx=3
        )

        self._build_plot_area()
        self._build_right_table()
        self.refresh_ids()
        self._rebuild_table()

    def _build_plot_area(self):
        """Khung do thi so khop nam o trai-duoi (cho bang ket qua cu)."""
        host = ttk.Frame(self.left_panel, height=460)
        host.pack(side="bottom", fill="x", pady=(6, 0))
        host.pack_propagate(False)
        header = ttk.Frame(host)
        header.pack(fill="x")
        ttk.Label(header, text="Đồ thị so khớp").pack(side="left", anchor="w")
        ttk.Button(header, text="Phóng to", command=self.open_plot_zoom).pack(side="right", padx=(6, 0))
        ttk.Button(header, text="Tải hình ảnh...", command=self.save_plot_image).pack(side="right")
        self.plot_viewer = ImageViewer(host)
        self.plot_viewer.pack(fill="both", expand=True)
        self.plot_viewer.label.bind("<Double-Button-1>", lambda _event: self.open_plot_zoom())

    def _build_right_table(self):
        """Bang ket qua tich luy thay cho Log o cot phai."""
        self.parameter_panel.pack_forget()
        self.log_label.pack_forget()
        self.log_panel.pack_forget()
        ttk.Label(self.right_panel, text="Bang ket qua so khop").pack(anchor="w", pady=(2, 2))
        self.template_info_var = tk.StringVar(value="Mau: chua nap template.")
        ttk.Label(
            self.right_panel,
            textvariable=self.template_info_var,
            font=("TkDefaultFont", 9, "bold"),
            wraplength=420,
            justify="left",
        ).pack(anchor="w", pady=(0, 6))
        self.table = ResultTable(
            self.right_panel,
            ["doi tuong", "center_x", "center_y", "radius", "goc_tho_deg", "goc_tinh_deg", "min_error"],
            height=14,
        )
        self.table.pack(fill="x")
        self.table.tree.column("doi tuong", width=96, anchor="center")
        self.table.tree.column("center_x", width=72, anchor="center")
        self.table.tree.column("center_y", width=72, anchor="center")
        self.table.tree.column("radius", width=68, anchor="center")
        self.table.tree.column("goc_tho_deg", width=88, anchor="center")
        self.table.tree.column("goc_tinh_deg", width=88, anchor="center")
        self.table.tree.column("min_error", width=80, anchor="center")
        actions = ttk.Frame(self.right_panel)
        actions.pack(fill="x", pady=(6, 0))
        ttk.Button(actions, text="Xoa bang", command=self.clear_table).pack(side="right")

    def refresh_ids(self):
        """Populate the stator ID combobox from the ROI step result."""
        roi_result = self.app.shared.get("roi_result")
        ids = [str(item["id"]) for item in roi_result["data"]["rois"]] if roi_result and roi_result["success"] else []
        self.roi_combo["values"] = ids
        if ids and not self.roi_id_var.get():
            self.roi_id_var.set(ids[0])

    def choose_roi(self):
        path = filedialog.askopenfilename(title="Chon ROI test", initialdir=str(INPUT_DIR))
        if path:
            self.roi_path_var.set(path)

    def _apply_loaded_template(self, template_data, template_roi_image):
        self.template_data = template_data
        self.template_roi_image = template_roi_image
        self.app.shared["template_data"] = template_data
        self.app.shared["template_roi_image"] = template_roi_image
        self._rebuild_table()

    def load_template(self):
        try:
            template_data, template_roi_image, _roi_path = load_template_bundle(TEMPLATE_DATA_PATH)
            self._apply_loaded_template(template_data, template_roi_image)
            messagebox.showinfo("Template", "Da nap template_data.json")
        except Exception as exc:
            messagebox.showerror("Template", str(exc))

    def load_template_file(self):
        target_path = ask_load_json_path(TEMPLATE_DATA_PATH, "Nap template tu file ngoai")
        if not target_path:
            return
        try:
            template_data, template_roi_image, _roi_path = load_template_bundle(target_path)
            self._apply_loaded_template(template_data, template_roi_image)
            messagebox.showinfo("Template", "Da nap template ngoai:\n{}".format(target_path))
        except Exception as exc:
            messagebox.showerror("Template", str(exc))

    def clear_table(self):
        """Reset cac dong test da tich luy."""
        self._result_rows = {}
        self._rebuild_table()

    def _roi_item_by_id(self, roi_id):
        effective_items = self.app.shared.get("roi_effective_items", {})
        if roi_id in effective_items:
            return effective_items[roi_id]
        roi_result = self.app.shared.get("roi_result")
        if roi_result and roi_result["success"]:
            for item in roi_result["data"]["rois"]:
                if item["id"] == roi_id:
                    return item
        return None

    def _resolve_roi_item(self):
        """Pick the test ROI: external file first, then selected ID, then first ROI."""
        roi_path = self.roi_path_var.get().strip()
        if roi_path:
            image = read_image(roi_path)
            if image is None:
                raise ValueError("Khong doc duoc ROI test.")
            roi_params = self.app.shared.get("roi_params") or load_preset(ROI_PRESET_PATH, DEFAULT_ROI_PARAMS)
            return build_roi_item_from_image(image, roi_params, roi_id=1)
        roi_id_text = self.roi_id_var.get().strip()
        if roi_id_text:
            item = self._roi_item_by_id(int(roi_id_text))
            if item is not None:
                return item
        effective_items = self.app.shared.get("roi_effective_items", {})
        if effective_items:
            return effective_items[sorted(effective_items.keys())[0]]
        roi_result = self.app.shared.get("roi_result")
        if roi_result and roi_result["success"] and roi_result["data"]["rois"]:
            return roi_result["data"]["rois"][0]
        raise ValueError("Hay chon stator ID (chay buoc 2 truoc) hoac chon file ROI test.")

    def _template_image(self):
        return self.template_roi_image if self.template_roi_image is not None else self.app.shared.get(
            "template_roi_image"
        )

    @staticmethod
    def _roi_center(roi_item):
        center_in_roi = roi_item.get("center_in_roi", (0.0, 0.0))
        return (
            float(roi_item.get("center_x", center_in_roi[0])),
            float(roi_item.get("center_y", center_in_roi[1])),
        )

    def _rebuild_table(self):
        """Cap nhat dong thong tin mau va cac dong test tich luy theo ID tang dan."""
        template = self.template_data or self.app.shared.get("template_data") or {}
        if self.template_data is None and template:
            self.template_data = template
        if template:
            t_center = template.get("center_full") or template.get("center", [0.0, 0.0])
            t_radius = float(template.get("radius_full", template.get("radius", 0.0)))
            t_id = template.get("source_id", "-")
            self.template_info_var.set(
                "Mau ID{} | center=({}, {}) | radius={}".format(
                    t_id,
                    int(round(float(t_center[0]))),
                    int(round(float(t_center[1]))),
                    int(round(t_radius)),
                )
            )
        else:
            self.template_info_var.set("Mau: chua nap template.")
        rows = [entry["row"] for entry in sorted(self._result_rows.values(), key=lambda item: item["sort_key"])]
        self.table.set_rows(rows)

    def _record_result(self, roi_item, match_data):
        test_cx, test_cy = self._roi_center(roi_item)
        roi_id = roi_item.get("id", 0)
        self._result_rows[roi_id] = {
            "sort_key": int(roi_id) if str(roi_id).isdigit() else 0,
            "row": (
                "test ID{}".format(roi_id),
                int(round(test_cx)),
                int(round(test_cy)),
                int(round(float(roi_item.get("radius_full", roi_item.get("radius", 0.0))))),
                round(normalize_display_angle_deg(match_data["coarse_angle_deg"]), 2),
                round(normalize_display_angle_deg(match_data["refined_angle_deg"]), 2),
                round(float(match_data["min_error"]), 4),
            ),
        }
        self._rebuild_table()

    def _plot_default_name(self):
        roi_id = self.roi_id_var.get().strip() or "manual"
        return "match_mse_plot_roi_{}.png".format(roi_id)

    def save_plot_image(self):
        if self.plot_image is None:
            messagebox.showwarning("Tải hình ảnh", "Chưa có đồ thị để lưu. Hãy run tab 5 trước.")
            return
        target_path = ask_save_image_path(
            initialdir=OUTPUT_DIR,
            initialfile=self._plot_default_name(),
            title="Lưu đồ thị Match MSE",
        )
        if not target_path:
            return
        write_image(target_path, self.plot_image)
        messagebox.showinfo("Tải hình ảnh", "Đã lưu đồ thị tại:\n{}".format(target_path))

    def open_plot_zoom(self):
        if self.plot_image is None:
            messagebox.showwarning("Phóng to", "Chưa có đồ thị để phóng to. Hãy run tab 5 trước.")
            return
        if self._plot_zoom_window is None or not self._plot_zoom_window.winfo_exists():
            zoom = tk.Toplevel(self)
            zoom.title("Đồ thị Match MSE")
            zoom.geometry("1380x860")
            zoom.minsize(980, 620)
            host = ttk.Frame(zoom, padding=8)
            host.pack(fill="both", expand=True)
            actions = ttk.Frame(host)
            actions.pack(fill="x", pady=(0, 6))
            ttk.Label(actions, text="Đồ thị phóng to").pack(side="left")
            ttk.Button(actions, text="Tải hình ảnh...", command=self.save_plot_image).pack(side="right")
            viewer = ImageViewer(host)
            viewer.pack(fill="both", expand=True)
            self._plot_zoom_window = zoom
            self._plot_zoom_viewer = viewer
            zoom.protocol("WM_DELETE_WINDOW", self._close_plot_zoom)
        self._plot_zoom_viewer.set_image(self.plot_image)
        self._plot_zoom_window.deiconify()
        self._plot_zoom_window.lift()
        self._plot_zoom_window.focus_force()

    def _close_plot_zoom(self):
        if self._plot_zoom_window is not None and self._plot_zoom_window.winfo_exists():
            self._plot_zoom_window.destroy()
        self._plot_zoom_window = None
        self._plot_zoom_viewer = None

    def run_step(self):
        self.refresh_ids()
        if self.template_data is None:
            self.template_data = self.app.shared.get("template_data")
        if self.template_data is None:
            try:
                template_data, template_roi_image, _roi_path = load_template_bundle(TEMPLATE_DATA_PATH)
                self._apply_loaded_template(template_data, template_roi_image)
            except Exception:
                messagebox.showwarning("Template", "Chua co template. Hay tao o tab 4 hoac Load Template.")
                return
        try:
            roi_item = self._resolve_roi_item()
        except Exception as exc:
            messagebox.showwarning("Matching", str(exc))
            return
        preset_bundle = load_radial_signature_preset()
        tab_params = self.app.shared.get("tab_edge_params") or preset_bundle["tab_edge_params"]
        radial_params = self.app.shared.get("radial_params") or preset_bundle["radial_params"]
        result = run_step_matching(roi_item, self.template_data, tab_params, radial_params)
        roi_logs = roi_item.get("logs") or []
        if roi_logs:
            result["logs"] = list(roi_logs) + list(result.get("logs", []))
        if not result["success"]:
            self.plot_image = None
            self.set_result(result)
            self.plot_viewer.set_image(None)
            if (
                self._plot_zoom_viewer is not None
                and self._plot_zoom_window is not None
                and self._plot_zoom_window.winfo_exists()
            ):
                self._plot_zoom_viewer.set_image(None)
            messagebox.showwarning("Matching", "\n".join(result.get("logs", ["Matching that bai."])))
            return

        match_data = result["data"]
        template_img = self._template_image()
        pair_view = make_pair_view(
            template_img,
            roi_item["roi"],
            left_label="Mau 0 do",
            right_label="Test ID{}".format(roi_item.get("id", "-")),
        )
        figure = _match_figure(
            match_data["mse_curve"],
            self.template_data.get("signature_raw", []),
            match_data["signature_raw"],
            float(roi_item.get("radius_full", roi_item.get("radius", 0.0))),
            float(match_data["refined_angle_deg"]),
            float(match_data["min_error"]),
        )
        display = {
            "ket_qua": pair_view,
            "stator_mau": template_img,
            "stator_test": roi_item["roi"],
        }
        for key, image in result["images"].items():
            if key not in display:
                display[key] = image
        result["images"] = display
        self.set_result(result)
        self.plot_image = figure
        self.plot_viewer.set_image(figure)
        if (
            self._plot_zoom_viewer is not None
            and self._plot_zoom_window is not None
            and self._plot_zoom_window.winfo_exists()
        ):
            self._plot_zoom_viewer.set_image(figure)
        self._record_result(roi_item, match_data)
