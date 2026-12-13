"""
gui.py — user interface (PyQt5/PyQt6; the plots are drawn by plots.py with pyqtgraph)

    PARAMETERS      table of every adjustable number: label, start value, limits, where it is shown
    DropZone        area that accepts a dragged file (.xlsx structure, .xy measured curve)
    LayerCard       the entries of ONE Material object; typing changes the material directly
    MultilayerApp   main window: holds self.materials (list of Material), shows R(q) and V(z),
                    runs the optimizer loop in the program itself

Data flow:
    entries  ->  Material objects  ->  build_stack()  ->  neutron_reflectivity() / xray_reflectivity()  ->  plots
                                        (the depth plots always show the graded profile: build_stack(graded=True))
    optimizer changes the same Material objects  ->  show_material() puts the numbers back in the entries
    measured .xy curves  ->  read_xy()  ->  x converted to q with the beam's k  ->  points on the R(q) plots

Colors: gui_style.colors holds the colors of the current theme (light / dark);
apply_theme() switches it together with the Qt stylesheet.
"""
from pathlib import Path
import time

import numpy as np

# Universal PyQt5 / PyQt6 compatibility
try:
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
        QPushButton, QLabel, QSpinBox, QDoubleSpinBox, QGroupBox, QSizePolicy,
        QScrollArea, QFrame, QLineEdit, QComboBox, QStackedWidget,
        QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog, QAbstractItemView
    )
    from PyQt6.QtCore import Qt, QTimer, pyqtSignal
    from PyQt6.QtGui import QIcon, QPalette, QColor
except ImportError:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
        QPushButton, QLabel, QSpinBox, QDoubleSpinBox, QGroupBox, QSizePolicy,
        QScrollArea, QFrame, QLineEdit, QComboBox, QStackedWidget,
        QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog, QAbstractItemView
    )
    from PyQt5.QtCore import Qt, QTimer, pyqtSignal
    from PyQt5.QtGui import QIcon, QPalette, QColor

from calculation import (Material, Interface, build_stack, neutron_reflectivity, xray_reflectivity,
                         PROFILE_NAMES, profile_weights,
                         critical_q, xray_critical_q, q_grid, mean_reflectivity, hybrid_period_limit,
                         energy_from_k, k_from_energy, glancing_angle, q_from_angle, H_OVER_M,
                         xray_wavelength, xray_energy, beam_footprint_factor)
from optimizer import (M_REFERENCE, reference_for_m, hayter_mook_start, GradientDescent, ArrayDescent, StackDescent, optimize,
                       count_groups)
from roughness_fit import DEFAULT_DRIFT_BOUND, DRIFT_DECIMALS, FIT_START_SIGMA, fit_roughness
from gui_style import THEMES, colors
from plots import PlotPanel, MiniPlot, framed, style_plot, DASH, DOT
from structure_file import (LIBRARY_DIR, load_library, sheet_names, read_layers, periodic_materials,
                            read_thickness_file, read_xy)

MAX_DEGREE = 6
NI_POTENTIAL = 0.2410  # µeV, the nickel reference for the supermirror m value
want_display_xray = True

# Default X-ray permittivities at Cu Kα1 (λ = 1.540562 Å, 8.048 keV): ε = (1 − δ + iβ)², with
# δ, β = (r_e λ² / 2π)·n_atoms·(f1, f2), f1 = Z + f′, f2 = f″ (International Tables Vol. C, Cu Kα1)
#   Ni  8.908 g/cm³  f′ = −3.0029  f″ = 0.5091  -> θ_c = 0.400°
#   Ti  4.506 g/cm³  f′ =  0.2191  f″ = 1.8069  -> θ_c = 0.297°
#   SiO2 (fused silica, the substrate of V_sub = 0.090 µeV) 2.20 g/cm³ -> θ_c = 0.216°
EPS_NI = 0.999951363 + 9.9055e-07j
EPS_TI = 0.999973185 + 2.1806e-06j
EPS_SIO2 = 0.999985752 + 1.8523e-07j
SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
CURVE_FILES = (".xy", ".dat", ".txt", ".csv")
Q_LABEL = "Momentum transfer <i>q</i> (Å<sup>−1</sup>)"           # axis titles of the plots (HTML)
Z_LABEL = "Depth <i>z</i> (Å) from the top of the first slice<br>(a rough surface starts above the nominal one)"             # measured curves; .xy is what Multifitting writes

FOOTPRINT_PARAMETERS = (
    ("beam_fwhm", "Beam FWHM (mm)", 0.0, 0.0, 1000.0, 0.005, 4,
     "Beam height at half maximum in the plane of incidence, measured across the beam. 0 disables footprint."),
    ("sample_length", "Sample length (mm)", 20.0, 0.0, 10000.0, 1.0, 2,
     "Length of the illuminated sample along the beam direction on its surface. 0 disables footprint."),
    ("smoothing", "Profile smoothing", 0.5, 0.0, 1.0, 0.01, 2,
     "Smoothing of the beam profile as in Multifitting. 0 gives a rectangular profile."),
    ("wings_width", "Wings width (mm)", 0.25, 0.0, 1000.0, 0.01, 3,
     "Full width of the rectangular wings of the beam profile."),
    ("wings_intensity", "Wings intensity", 0.0, 0.0, 1.0, 0.01, 5,
     "Relative height of the rectangular wings. 0 gives only the main beam profile."),
    ("sample_x", "Sample X (mm)", 0.0, -1000.0, 1000.0, 0.1, 3,
     "Sample centre offset along its surface, with the same sign convention as Multifitting."),
    ("sample_z", "Sample Z (mm)", 0.0, -1000.0, 1000.0, 0.01, 4,
     "Sample height offset, with the same sign convention as Multifitting."),
)


# ==============================================================================
# Helpers
# ==============================================================================
def safe_float(text, default):
    """Number from an entry ('1,5' and '1.5' both work); `default` if it is not a number."""
    try:
        return float(str(text).strip().replace(',', '.'))
    except ValueError:
        return default


def parse_value_list(text):
    values = [safe_float(token, None) for token in text.replace(";", " ").split()]
    if values and all(value is not None and np.isfinite(value) for value in values):
        return np.array(values)
    return None


def list_clipboard_row(entry, paste, quantity):
    row = QHBoxLayout()
    copy_button = QPushButton("Copy")
    copy_button.setToolTip(f"Copy all {quantity} values in this field")
    copy_button.clicked.connect(lambda: QApplication.clipboard().setText(entry.text()))
    row.addWidget(copy_button)
    paste_button = QPushButton("Paste")
    paste_button.setToolTip(f"Replace all {quantity} values with the numbers from the clipboard (Å)")
    paste_button.clicked.connect(paste)
    row.addWidget(paste_button)
    row.addStretch(1)
    return row


def qenum(owner, group, name):
    """Qt6 uses scoped enums (Qt.Orientation.Horizontal), Qt5 flat ones (Qt.Horizontal)."""
    scoped = getattr(owner, group, None)
    if scoped is not None and hasattr(scoped, name):
        return getattr(scoped, name)
    return getattr(owner, name)


def dropped_path(event, extensions=(".xlsx",)):
    """Path of the first file with one of these extensions in a drag-and-drop event, or None."""
    if not event.mimeData().hasUrls():
        return None
    for url in event.mimeData().urls():
        path = url.toLocalFile()
        if path.lower().endswith(tuple(extensions)):
            return path
    return None


def program_icon():
    """The program icon: icon.png (made from icon.svg) next to this file, else icon.svg itself."""
    folder = Path(__file__).resolve().parent
    for name in ("icon.png", "icon.ico", "icon.svg"):
        if (folder / name).exists():
            return QIcon(str(folder / name))
    return QIcon()


def number_entry(lo, hi, step, decimals, width, tip=""):
    """Number entry of the material cards, like the parameter entries: mouse wheel and arrows change it."""
    entry = QDoubleSpinBox()
    entry.setDecimals(decimals)
    entry.setRange(lo, hi)
    entry.setSingleStep(step)
    entry.setMaximumWidth(width)
    entry.setToolTip(tip)
    return entry


def mix_text(weights):
    """'100 % erf' or '70 % erf + 30 % exp': the normalized mix of a boundary profile."""
    w = profile_weights(weights)
    return " + ".join(f"{100 * wk:.0f} % {name}" for wk, name in zip(w, PROFILE_NAMES) if wk > 0)


class DropZone(QLabel):
    """Area that accepts a dragged file with one of the given extensions and reports its path."""
    file_dropped = pyqtSignal(str)

    def __init__(self, text, extensions=(".xlsx",)):
        super().__init__(text)
        self.extensions = extensions
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self.setWordWrap(True)
        self.setAlignment(qenum(Qt, 'AlignmentFlag', 'AlignCenter'))
        self.setMinimumHeight(50)

    def dragEnterEvent(self, event):
        if dropped_path(event, self.extensions):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        path = dropped_path(event, self.extensions)
        if path:
            event.acceptProposedAction()
            self.file_dropped.emit(path)


# ==============================================================================
# One material card
# ==============================================================================
class LayerCard(QFrame):
    """
    Entries of one Material object.
        read_entries()   entries  -> material   (called whenever a number is typed)
        show_material()  material -> entries    (called after the program changed the material)
    """
    changed = pyqtSignal()                 # the material was edited -> recalculate
    remove_requested = pyqtSignal(object)
    file_dropped = pyqtSignal(object, str) # (this card, path of an .xlsx with this material's thicknesses)

    def __init__(self, material, n_repeats, color, library=None):
        super().__init__()
        self.setObjectName("LayerCard")
        self.setFrameShape(qenum(QFrame, 'Shape', 'StyledPanel'))
        self.material = material
        self.n_repeats = n_repeats
        self.color = color
        self._showing = False              # True while show_material() fills the entries

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 6, 8, 6)
        outer.setSpacing(4)

        # ---- header: material and remove button ----
        head = QHBoxLayout()
        self.swatch = QLabel("■")
        self.swatch.setStyleSheet(f"color: {color}; font-size: 13pt; background: transparent;")
        head.addWidget(self.swatch)
        head.addWidget(QLabel("Material:"))
        self.cmb_name = QComboBox()                          # library materials; any other name can be typed
        self.cmb_name.setEditable(True)
        self.cmb_name.setInsertPolicy(qenum(QComboBox, 'InsertPolicy', 'NoInsert'))
        self.cmb_name.setSizeAdjustPolicy(qenum(QComboBox, 'SizeAdjustPolicy', 'AdjustToMinimumContentsLengthWithIcon'))
        self.cmb_name.setMinimumWidth(90)
        self.cmb_name.setToolTip("Choose a material of the library (fills V and ε), or type any name")
        self.set_library(library or {})
        head.addWidget(self.cmb_name, 1)
        self.btn_remove = QPushButton("✕")
        self.btn_remove.setFixedWidth(28)
        self.btn_remove.setToolTip("Remove this material")
        head.addWidget(self.btn_remove)
        outer.addLayout(head)

        # ---- material properties and the common upper-boundary width ----
        properties = QGridLayout()
        properties.setColumnStretch(1, 1)
        self.ed_pot = number_entry(-10.0, 10.0, 0.001, 4, 85, "Neutron potential of the material (µeV)")
        self.ed_eps_re = number_entry(0.5, 1.5, 1e-6, 9, 115,
                                      "Real part of the dielectric permittivity at the X-ray energy in use")
        self.ed_eps_im = number_entry(0.0, 0.1, 1e-7, 11, 125, "Imaginary part (absorption, > 0)")
        self.lbl_sigma = QLabel("Upper boundary σ (Å)")
        self.ed_sigma = number_entry(0.0, 1000.0, 0.5, 2, 70,
                                     "rms roughness of the upper boundary of every layer of this material (0 = sharp)")
        self.ed_drift = number_entry(-0.5, 0.5, 0.001, DRIFT_DECIMALS, 100,
                                    "Linear change in % of nominal thickness per period, centered on the stack. "
                                    "Positive makes layers thicker towards the substrate. A value of 0 disables drift.")
        for row, (label, entry) in enumerate(((QLabel("V (µeV)"), self.ed_pot),
                                              (QLabel("X-ray ε (real)"), self.ed_eps_re),
                                              (QLabel("X-ray ε (imag)"), self.ed_eps_im),
                                              (self.lbl_sigma, self.ed_sigma),
                                              (QLabel("Linear drift (%/period)"), self.ed_drift))):
            properties.addWidget(label, row, 0)
            properties.addWidget(entry, row, 1)
        outer.addLayout(properties)

        # ---- upper-boundary profile: mix of erf, lin and exp ----
        rough_row = QHBoxLayout()
        tips = {"erf": "error-function step: Gaussian roughness, smooth on both sides",
                "lin": "straight ramp: a uniform mixing zone of width √12·σ",
                "exp": "exponential step: steep in the middle with long tails"}
        self.profile_edits = []
        for name in PROFILE_NAMES:
            rough_row.addWidget(QLabel(name))
            entry = number_entry(0.0, 1.0, 0.1, 2, 58,
                                 f"Weight 0 … 1 of the {tips[name]}. The boundary is the weighted mix of the three "
                                 "steps. The weights are divided by their sum and shared by this material's layers.")
            rough_row.addWidget(entry)
            self.profile_edits.append(entry)
        self.lbl_mix = QLabel("")
        self.lbl_mix.setObjectName("Formula")
        rough_row.addStretch(1)
        outer.addLayout(rough_row)
        self.lbl_mix.setWordWrap(True)
        outer.addWidget(self.lbl_mix)

        self.layer_sigma_box = QWidget()
        sigma_layout = QVBoxLayout(self.layer_sigma_box)
        sigma_layout.setContentsMargins(0, 0, 0, 0)
        sigma_heading = QLabel("Upper-boundary σ of each layer (Å), top layer first")
        sigma_heading.setWordWrap(True)
        sigma_layout.addWidget(sigma_heading)
        self.ed_layer_sigmas = QLineEdit()
        self.ed_layer_sigmas.setMaxLength(1_000_000)
        self.ed_layer_sigmas.setToolTip("One value per layer with positive thickness, separated by spaces or ';'.")
        self.ed_layer_sigmas.textEdited.connect(self.read_layer_sigmas)
        sigma_layout.addWidget(self.ed_layer_sigmas)
        sigma_layout.addLayout(list_clipboard_row(self.ed_layer_sigmas, self.paste_layer_sigmas, "roughness"))
        self.lbl_layer_sigmas = QLabel()
        self.lbl_layer_sigmas.setObjectName("Formula")
        self.lbl_layer_sigmas.setWordWrap(True)
        sigma_layout.addWidget(self.lbl_layer_sigmas)
        outer.addWidget(self.layer_sigma_box)

        # ---- thickness law and its entries, followed by the preview ----
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Thickness law d(t):"))
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["Linear", "Polynomial", "User-determined", "Stack", "Hybrid"])
        mode_row.addWidget(self.cmb_mode)
        mode_row.addStretch(1)
        outer.addLayout(mode_row)

        self.hybrid_controls = QWidget()
        hybrid_layout = QVBoxLayout(self.hybrid_controls)
        hybrid_layout.setContentsMargins(0, 0, 0, 0)
        law_row = QHBoxLayout()
        law_row.addWidget(QLabel("Continuous law"))
        self.cmb_hybrid_law = QComboBox()
        self.cmb_hybrid_law.addItem("Linear", "linear")
        self.cmb_hybrid_law.addItem("Polynomial", "poly")
        self.cmb_hybrid_law.currentIndexChanged.connect(self.on_hybrid_law_changed)
        law_row.addWidget(self.cmb_hybrid_law)
        law_row.addStretch(1)
        hybrid_layout.addLayout(law_row)
        self.lbl_hybrid_sections = QLabel()
        self.lbl_hybrid_sections.setWordWrap(True)
        self.lbl_hybrid_sections.setObjectName("Formula")
        hybrid_layout.addWidget(self.lbl_hybrid_sections)
        outer.addWidget(self.hybrid_controls)

        linear_page = QWidget()
        lg = QGridLayout(linear_page)
        lg.setContentsMargins(0, 0, 0, 0)
        self.ed_start = number_entry(-10000.0, 100000.0, 1.0, 2, 100, "Thickness (Å) of the period on the substrate (t = 0)")
        self.ed_end = number_entry(-10000.0, 100000.0, 1.0, 2, 100, "Thickness (Å) of the top period (t = 1)")
        lg.addWidget(QLabel("d_start (Å):"), 0, 0)
        lg.addWidget(self.ed_start, 0, 1)
        lg.addWidget(QLabel("d_end (Å):"), 1, 0)
        lg.addWidget(self.ed_end, 1, 1)
        formula = QLabel("d(t) = d_start + (d_end − d_start)·t\n"
                         "t: 0 at the substrate, 1 at the top")
        formula.setObjectName("Formula")
        lg.addWidget(formula, 2, 0, 1, 2)

        poly_page = QWidget()
        pv = QVBoxLayout(poly_page)
        pv.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Degree:"))
        self.spin_deg = QSpinBox()
        self.spin_deg.setRange(1, MAX_DEGREE)
        row.addWidget(self.spin_deg)
        row.addStretch(1)
        pv.addLayout(row)
        self.lbl_formula = QLabel()
        self.lbl_formula.setObjectName("Formula")
        self.lbl_formula.setWordWrap(True)
        pv.addWidget(self.lbl_formula)
        grid = QGridLayout()
        self.coef_labels, self.coef_edits = [], []
        for k in range(MAX_DEGREE + 1):
            label, entry = QLabel(f"c{k}:"), number_entry(-1e6, 1e6, 1.0, 6, 110, f"Coefficient of t^{k} (Å)")
            grid.addWidget(label, k, 0)
            grid.addWidget(entry, k, 1)
            self.coef_labels.append(label)
            self.coef_edits.append(entry)
        grid.setColumnStretch(1, 1)
        pv.addLayout(grid)

        user_page = QWidget()                                # the thickness in every period, e.g. from a file
        uv = QVBoxLayout(user_page)
        uv.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Thickness in each period (Å), top period first:")
        hint.setWordWrap(True)
        uv.addWidget(hint)
        self.ed_user = QLineEdit()
        self.ed_user.setMaxLength(1_000_000)                # room for arrays up to 20,000 periods
        self.ed_user.setToolTip("Values separated by spaces or ';'. With N equal to their number they are used as they are, "
                                "for another N they are interpolated.")
        uv.addWidget(self.ed_user)
        uv.addLayout(list_clipboard_row(self.ed_user, self.paste_thicknesses, "thickness"))
        self.user_drop = DropZone("Drop an .xlsx with this material's thicknesses (nm)")
        self.user_drop.setMinimumHeight(40)
        self.user_drop.file_dropped.connect(lambda path: self.file_dropped.emit(self, path))
        uv.addWidget(self.user_drop)
        self.lbl_user = QLabel("")
        self.lbl_user.setObjectName("Formula")
        self.lbl_user.setWordWrap(True)
        uv.addWidget(self.lbl_user)
        self.thickness_pages = (linear_page, poly_page, user_page, self.build_stack_page())
        for page in self.thickness_pages:
            outer.addWidget(page)

        self.plot = MiniPlot()                               # thickness in every period
        outer.addWidget(framed(self.plot))

        self.lbl_warn = QLabel("")
        self.lbl_warn.setWordWrap(True)
        self.lbl_warn.setStyleSheet(f"color: {colors['warning']}; font-weight: bold; background: transparent;")
        outer.addWidget(self.lbl_warn)

        # ---- connections ----
        for entry in [self.ed_pot, self.ed_eps_re, self.ed_eps_im, self.ed_sigma, self.ed_drift,
                      self.ed_start, self.ed_end] + self.profile_edits + self.coef_edits:
            entry.valueChanged.connect(self.read_entries)
        self.ed_user.textChanged.connect(self.read_user_thicknesses)
        self.cmb_name.editTextChanged.connect(self.read_entries)
        self.cmb_name.activated.connect(self.on_library_choice)
        self.cmb_mode.currentIndexChanged.connect(self.on_mode_changed)
        self.spin_deg.valueChanged.connect(self.on_degree_changed)
        self.btn_remove.clicked.connect(lambda: self.remove_requested.emit(self))

        self.show_material()

    def build_stack_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Top group first. The last group uses the remaining periods.")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.stack_table = QTableWidget(0, 3)
        self.stack_table.setHorizontalHeaderLabels(["Layers", "d (Å)", "Total (Å)"])
        self.stack_table.setToolTip("d is the thickness of each layer. Total is Layers × d. "
                                    "Either thickness can be edited. Zero thickness omits these layers.")
        self.stack_table.horizontalHeader().setSectionResizeMode(qenum(QHeaderView, 'ResizeMode', 'Stretch'))
        self.stack_table.verticalHeader().hide()
        self.stack_table.setSelectionMode(qenum(QAbstractItemView, 'SelectionMode', 'SingleSelection'))
        self.stack_table.setSelectionBehavior(qenum(QAbstractItemView, 'SelectionBehavior', 'SelectRows'))
        off = qenum(Qt, 'ScrollBarPolicy', 'ScrollBarAlwaysOff')
        self.stack_table.setHorizontalScrollBarPolicy(off)
        self.stack_table.setVerticalScrollBarPolicy(off)
        self.stack_table.itemChanged.connect(self.read_stack_item)
        layout.addWidget(self.stack_table)

        buttons = QHBoxLayout()
        self.btn_add_stack = QPushButton("+ Stack")
        self.btn_add_stack.setToolTip("Split a group into two, keeping the current thicknesses")
        self.btn_add_stack.clicked.connect(self.add_stack_group)
        self.btn_remove_stack = QPushButton("− Stack")
        self.btn_remove_stack.setToolTip("Merge the selected group's periods into a neighbouring group")
        self.btn_remove_stack.clicked.connect(self.remove_stack_group)
        buttons.addWidget(self.btn_add_stack)
        buttons.addWidget(self.btn_remove_stack)
        layout.addLayout(buttons)
        self.lbl_stack = QLabel()
        self.lbl_stack.setObjectName("Formula")
        self.lbl_stack.setWordWrap(True)
        layout.addWidget(self.lbl_stack)
        return page

    def show_stack_groups(self, selected_row=None):
        groups = self.material.stack_groups(self.n_repeats)
        periods = self.material.stack_period_count(self.n_repeats)
        table = self.stack_table
        if selected_row is None:
            selected_row = table.currentRow()
        blocked = table.blockSignals(True)
        table.setRowCount(len(groups))
        editable = qenum(Qt, 'ItemFlag', 'ItemIsEditable')
        for row, (count, width) in enumerate(groups):
            for col, value in enumerate((str(count), f"{width:.12g}", f"{count * width:.12g}")):
                item = table.item(row, col)
                if item is None:
                    item = QTableWidgetItem()
                    table.setItem(row, col, item)
                item.setText(value)
                remaining = col == 0 and row == len(groups) - 1
                item.setFlags(item.flags() & ~editable if remaining else item.flags() | editable)
                item.setToolTip("Remaining layers after the preceding groups" if remaining else "")
        table.setFixedHeight(table.horizontalHeader().sizeHint().height() + table.verticalHeader().length()
                             + 2 * table.frameWidth())
        if groups:
            table.selectRow(min(max(0, selected_row), len(groups) - 1))
        table.blockSignals(blocked)
        self.btn_add_stack.setEnabled(len(groups) < periods)
        self.btn_remove_stack.setEnabled(len(groups) > 1)
        total = sum(count * width for count, width in groups)
        self.lbl_stack.setText(f"{len(groups)} groups · {periods} periods · {total:.8g} Å total")

    def apply_stack_groups(self, groups, row):
        if not np.isfinite(sum(count * width for count, width in groups)):
            self.show_stack_groups(row)
            self.lbl_stack.setText("The total thickness is too large.")
            return
        self.material.set_stack_groups(groups)
        self.show_stack_groups(row)
        self.draw_graph()
        self.changed.emit()

    def read_stack_item(self, item):
        groups = self.material.stack_groups(self.n_repeats)
        row, column = item.row(), item.column()
        if not 0 <= row < len(groups):
            return
        count, width = groups[row]
        value = safe_float(item.text(), np.nan)
        problem = None
        if column == 0:
            remaining, last_width = groups[-1]
            maximum = count + remaining - 1
            if row == len(groups) - 1 or not (1 <= value <= maximum and value.is_integer()):
                problem = f"Enter a whole number from 1 to {maximum} in an editable layer count."
            else:
                groups[row] = (int(value), width)
                groups[-1] = (remaining + count - int(value), last_width)
        elif np.isfinite(value) and value >= 0:
            groups[row] = (count, value / count if column == 2 else value)
        else:
            problem = "Enter a finite, non-negative thickness in Å."
        if problem:
            self.show_stack_groups(row)
            self.lbl_stack.setText(problem)
        else:
            self.apply_stack_groups(groups, row)

    def add_stack_group(self):
        groups = self.material.stack_groups(self.n_repeats)
        row = self.stack_table.currentRow()
        if row < 0 or groups[row][0] < 2:
            row = next((i for i in reversed(range(len(groups))) if groups[i][0] > 1), -1)
        if row < 0:
            return
        count, width = groups[row]
        first = count // 2
        groups[row:row + 1] = [(first, width), (count - first, width)]
        self.apply_stack_groups(groups, row + 1)

    def remove_stack_group(self):
        groups = self.material.stack_groups(self.n_repeats)
        if len(groups) <= 1:
            return
        row = max(0, self.stack_table.currentRow())
        count, _ = groups.pop(row)
        neighbour = min(row, len(groups) - 1)
        other_count, width = groups[neighbour]
        groups[neighbour] = (other_count + count, width)
        self.apply_stack_groups(groups, neighbour)

    def set_color(self, color):
        """New line color (after a theme change) and redraw."""
        self.color = color
        self.swatch.setStyleSheet(f"color: {color}; font-size: 13pt; background: transparent;")
        self.lbl_warn.setStyleSheet(f"color: {colors['warning']}; font-weight: bold; background: transparent;")
        self.draw_graph()

    def set_library(self, library):
        """Fill the name list with the materials of the library, keeping the name shown."""
        self.library = library
        shown = self.cmb_name.currentText()
        self.cmb_name.blockSignals(True)
        self.cmb_name.clear()
        self.cmb_name.addItems(list(library))
        self.cmb_name.setEditText(shown)
        self.cmb_name.blockSignals(False)

    def on_library_choice(self, index):
        """A library material was picked from the list: take its name, V and ε (σ and thicknesses stay)."""
        name = self.cmb_name.itemText(index)
        if name not in self.library:
            return
        self.material.name = name
        self.material.potential, self.material.epsilon = self.library[name]
        self.show_material()
        self.changed.emit()

    # ---- entries -> material ----
    def read_entries(self, *_):
        if self._showing:
            return
        mat = self.material
        mat.name = self.cmb_name.currentText().strip()
        mat.potential = self.ed_pot.value()
        mat.epsilon = complex(self.ed_eps_re.value(), self.ed_eps_im.value())
        mat.sigma = self.ed_sigma.value()
        mat.thickness_drift = self.ed_drift.value()
        for k, entry in enumerate(self.profile_edits):
            mat.profile[k] = entry.value()
        self.lbl_mix.setText("= " + mix_text(mat.profile))
        mat.linear[0] = self.ed_start.value()
        mat.linear[1] = self.ed_end.value()
        for k in range(len(mat.poly)):
            mat.poly[k] = self.coef_edits[k].value()
        self.draw_graph()
        self.changed.emit()

    def read_user_thicknesses(self, text):
        if self._showing:
            return
        values = parse_value_list(text)
        if values is not None:
            self.material.user = values
            self.draw_graph()
            self.changed.emit()

    def paste_thicknesses(self):
        text = " ".join(QApplication.clipboard().text().split())
        if len(text) > self.ed_user.maxLength():
            self.lbl_user.setText("The clipboard contents are too long for this field.")
        elif parse_value_list(text) is None:
            self.lbl_user.setText("The clipboard must contain a list of thicknesses in Å.")
        elif text == self.ed_user.text():
            self.draw_graph()
        else:
            self.ed_user.setText(text)

    def read_layer_sigmas(self, text):
        mat = self.material
        present = mat.thicknesses(self.n_repeats) > 0
        count = int(present.sum())
        values = parse_value_list(text)
        if values is None or values.size != count or np.any((values < 0) | (values > 1000)):
            self.lbl_layer_sigmas.setText(f"Enter {count} roughness values from 0 to 1000 Å.")
            return False
        widths = mat.roughnesses(self.n_repeats)
        widths[present] = values
        mat.set_layer_sigmas(widths)
        self.lbl_layer_sigmas.setText(f"{count} values")
        self.changed.emit()
        return True

    def paste_layer_sigmas(self):
        text = " ".join(QApplication.clipboard().text().split())
        if len(text) > self.ed_layer_sigmas.maxLength():
            self.lbl_layer_sigmas.setText("The clipboard contents are too long for this field.")
        elif self.read_layer_sigmas(text):
            self.ed_layer_sigmas.setText(text)

    def show_layer_sigmas(self, thicknesses):
        mat = self.material
        self.lbl_sigma.setVisible(not mat.individual_sigma)
        self.ed_sigma.setVisible(not mat.individual_sigma)
        self.layer_sigma_box.setVisible(mat.individual_sigma)
        if mat.individual_sigma:
            widths = mat.roughnesses(self.n_repeats)[thicknesses > 0]
            self.ed_layer_sigmas.setText(" ".join(str(float(width)).removesuffix(".0") for width in widths))
            self.ed_layer_sigmas.setCursorPosition(0)
            self.ed_layer_sigmas.setEnabled(bool(widths.size))
            self.lbl_layer_sigmas.setText(f"{widths.size} values" if widths.size else "No layers with positive thickness.")

    def on_mode_changed(self, index):
        if self._showing:
            return
        if index == 1:
            self.material.switch_to_poly(self.n_repeats)
        elif index == 2:
            self.material.switch_to_user(self.n_repeats)   # keeps a loaded array, else the current thicknesses
        elif index == 3:
            self.material.switch_to_stack(self.n_repeats)
        elif index == 4:
            self.material.switch_to_hybrid()
        else:
            self.material.mode = "linear"
        self.show_material()
        self.changed.emit()

    def on_hybrid_law_changed(self, _):
        if self._showing:
            return
        mat = self.material
        mat.hybrid_law = self.cmb_hybrid_law.currentData()
        if mat.hybrid_law == "poly" and not np.any(mat.poly):
            mat.poly[:2] = mat.linear[0], mat.linear[1] - mat.linear[0]
        self.show_material()
        self.changed.emit()

    def show_hybrid_sections(self):
        mat = self.material
        count = mat.stack_period_count(self.n_repeats)
        self.thickness_pages[0].setVisible(mat.hybrid_law == "linear")
        self.thickness_pages[1].setVisible(mat.hybrid_law == "poly")
        self.thickness_pages[2].hide()
        self.thickness_pages[3].setVisible(count > 0)
        self.lbl_hybrid_sections.setText(f"Stack: {count} periods · Continuous: {self.n_repeats - count} periods")
        if count:
            self.show_stack_groups()

    def on_degree_changed(self, degree):
        if self._showing:
            return
        self.material.set_degree(degree)
        self.show_material()
        self.changed.emit()

    # ---- material -> entries ----
    def show_material(self):
        mat = self.material
        degree = len(mat.poly) - 1
        self._showing = True
        self.cmb_name.setEditText(mat.name)
        self.ed_pot.setValue(mat.potential)
        self.ed_eps_re.setValue(mat.epsilon.real)
        self.ed_eps_im.setValue(mat.epsilon.imag)
        self.ed_sigma.setValue(mat.sigma)
        self.ed_drift.setValue(mat.thickness_drift)
        for weight, entry in zip(mat.profile, self.profile_edits):
            entry.setValue(weight)
        self.lbl_mix.setText("= " + mix_text(mat.profile))
        self.ed_start.setValue(mat.linear[0])
        self.ed_end.setValue(mat.linear[1])
        page = {"linear": 0, "poly": 1, "user": 2, "stack": 3, "hybrid": 4}[mat.mode]
        self.cmb_mode.setCurrentIndex(page)
        self.hybrid_controls.setVisible(mat.mode == "hybrid")
        if mat.mode == "hybrid":
            self.cmb_hybrid_law.setCurrentIndex(self.cmb_hybrid_law.findData(mat.hybrid_law))
            self.show_hybrid_sections()
        else:
            for index, widget in enumerate(self.thickness_pages):
                widget.setVisible(index == page)
            if mat.mode == "stack":
                self.show_stack_groups()
        self.ed_user.setText(" ".join(f"{d:g}" for d in mat.user))
        self.spin_deg.setValue(degree)
        for k, (label, entry) in enumerate(zip(self.coef_labels, self.coef_edits)):
            label.setVisible(k <= degree)
            entry.setVisible(k <= degree)
            entry.setValue(mat.poly[k] if k <= degree else 0.0)
        terms = ["c0", "c1·t"] + [f"c{k}·t{str(k).translate(SUPERSCRIPT)}" for k in range(2, degree + 1)]
        self.lbl_formula.setText("d(t) = " + " + ".join(terms))
        self._showing = False
        self.draw_graph()

    def draw_graph(self):
        """Preview the nominal thicknesses of this material, top period first."""
        N = max(self.n_repeats, 1)
        period = np.arange(1, N + 1)
        d = self.material.thicknesses(N)
        self.show_layer_sigmas(d)

        n_user = self.material.user.size
        if self.material.mode == "user":
            self.lbl_user.setText(f"{n_user} values" + (" — used as they are." if n_user == N else
                                  f" — N = {N}, so they are interpolated (set N = {n_user} to use them as they are)."))
        negative = int(np.sum(d < 0))
        missing = int(np.sum(d == 0))
        if negative:
            self.lbl_warn.setText(f"⚠ d < 0 in {negative} of {N} periods — those layers are left out")
        self.lbl_warn.setVisible(negative > 0)
        title = f"{self.material.name or '—'}: {d.min():.1f} … {d.max():.1f} Å"
        if missing:
            title += f"  ({missing} × 0)"
        split = None
        if self.material.mode == "hybrid":
            count = self.material.stack_period_count(N)
            if 0 < count < N:
                split = (N - count if self.material.hybrid_substrate else count) + 0.5
        self.plot.draw(period, d, self.color, title, steps=self.material.mode == "stack", split=split)


# ==============================================================================
# Every adjustable number of the program: shown and edited in the app
# ==============================================================================
# decimals = 0 gives an integer entry, a tuple as start value a choice list. The group decides where it appears.
#  key              label                          start           min      max       step     dec  group       tooltip
PARAMETERS = [
    ("V_vac",          "V_vac (µeV)",                0.0,            -2.0,    5.0,      0.01,    3,   "structure", "Potential of the medium above the mirror"),
    ("V_sub",          "V_sub (µeV)",                0.090,          -2.0,    5.0,      0.01,    3,   "structure", "Potential of the substrate"),
    ("eps_vac_re",     "ε_vac real",                 1.0,            0.5,     1.5,      1e-6,    9,   "structure", "X-ray permittivity of the medium above the mirror (real part)"),
    ("eps_sub_re",     "ε_sub real",                 EPS_SIO2.real,  0.5,     1.5,      1e-6,    9,   "structure", "X-ray permittivity of the substrate (real part); default: fused silica at Cu Kα"),
    ("eps_vac_im",     "ε_vac imag",                 0.0,            0.0,     0.1,      1e-7,    10,  "structure", "X-ray permittivity of the medium above the mirror (imaginary part)"),
    ("eps_sub_im",     "ε_sub imag",                 EPS_SIO2.imag,  0.0,     0.1,      1e-7,    10,  "structure", "X-ray permittivity of the substrate (imaginary part)"),
    ("N",              "Repetitions N",              30,             1,       20000,    1,       0,   "structure", "How many times the unit cell (all materials) is repeated"),
    ("hybrid_split",    "Boundary by",               ("Period count", "Period thickness"), None, None, None, None, "hybrid",
     "Use a fixed count, or find the contiguous section from the selected side where the reference period thickness D is at most the threshold."),
    ("hybrid_side",     "Stack side",                ("Substrate", "Surface"), None, None, None, None, "hybrid",
     "Start the stack section at this end of the structure."),
    ("hybrid_count",    "Stack periods",             15,             0,       20000,    1,       0,   "hybrid",
     "Number of periods in the stack section, limited by Repetitions N."),
    ("hybrid_threshold","D threshold (Å)",           150.0,          0.0,     200000.0, 1.0,     2,   "hybrid",
     "D is the sum of all layer thicknesses in a period in the reference profiles, before applying the hybrid stacks."),

    ("sigma_sub",      "Substrate σ (Å)",            3.0,            0.0,     1000.0,   0.5,     2,   "interface", "rms roughness of the substrate surface (boundary between the last layer and the substrate); 0 = sharp"),
    ("sub_erf",        "Substrate erf",              1.0,            0.0,     1.0,      0.1,     2,   "interface", "Weight 0 … 1 of the error-function step in the substrate boundary"),
    ("sub_lin",        "Substrate lin",              0.0,            0.0,     1.0,      0.1,     2,   "interface", "Weight 0 … 1 of the linear ramp in the substrate boundary"),
    ("sub_exp",        "Substrate exp",              0.0,            0.0,     1.0,      0.1,     2,   "interface", "Weight 0 … 1 of the exponential step in the substrate boundary"),
    ("rough_method",   "Roughness method",           ("factor (fast)", "slices (exact, slow)"), None, None, None, None, "interface",
     "factor: sharp layers, the reflection of every boundary × the Fourier transform of its roughness profile — one step per layer, "
     "same as Multifitting, good while σ is well below the layer thicknesses. slices: the blurred profile itself cut into thin slices — "
     "exact also for overlapping transitions / intermixing, but tens of times slower"),
    ("slice_d",        "Slice thickness d (Å)",      2.0,            0.05,    100.0,    0.5,     2,   "interface", "The smooth transitions are cut into slices of at most d. Equal slices act as a grating with a false peak at q = 2π/d, so the largest d accepted is π/(4·q max) of the plots (the peak then lies beyond 8·q max)"),
    ("chaos",          "Chaos 0…1",                  0.0,            0.0,     1.0,      0.05,    2,   "interface", "Every boundary gets its own width σ·(1 + chaos·u), u random in [−1, 1]"),
    ("seed",           "Random seed",                1,              0,       999999,   1,       0,   "interface", "Same seed = same random structure (reproducible curves); change it for another realization"),
    ("thick_error",    "poisson noize (%)",          0.0,            0.0,     5.0,      0.5,     2,   "interface", "Independent random thickness deviations for each coating layer, in % of its nominal thickness. The distribution is selected below. The deviation is added to the linear drift before roughness is applied."),
    ("error_shape",    "Noise distribution",         ("Gaussian (σ = noise)", "uniform (± noise)"), None, None, None, None, "interface", "Gaussian: the noise level gives the standard deviation. Uniform: deviations are between ± the noise level, with standard deviation noise/√3."),
    ("realizations",   "Random structures",          1,              1,       500,      1,       0,   "interface", "With thickness noise or chaos: calculate this many random structures (seeds seed, seed+1, …). The plots show their mean R and the 16–84 % band, the title ⟨R⟩ as mean ± standard deviation"),

    ("file_order",     "First row of the sheet is",  ("top (ambient side)", "bottom (substrate side)"), None, None, None, None, "file", "Order of the rows in the structure file"),
    ("file_sigma",     "σ upper of loaded layers (Å)", 3.0,          0.0,     1000.0,   0.5,     2,   "file",      "Roughness given to every layer read from the file (each card can be changed afterwards)"),

    ("energy",         "Energy E (meV)",             energy_from_k(2 * np.pi / 5.0), 1e-4, 1e5, 0.1, 4, "beam", "Neutron energy — editing it updates k"),
    ("k",              "Momentum k = p/ħ (Å⁻¹)",     2 * np.pi / 5.0, 1e-3,   100.0,    0.01,    5,   "beam",      "Neutron wave vector — editing it updates E"),

    ("E_x",            "X-ray energy E (keV)",       xray_energy(1.540562), 0.1, 500.0, 0.01,   5,   "xray",      "Photon energy — editing it updates λ. The materials' ε must belong to this energy"),
    ("lambda_x",       "X-ray wavelength λ (Å)",     1.540562,       0.01,    200.0,    0.001,   6,   "xray",      "Photon wavelength — editing it updates E (default: Cu Kα1)"),
    ("polarization",   "Polarization",               ("s", "p"),     None,    None,     None,    None, "xray",     "s: E field parallel to the surface · p: in the plane of incidence"),
    ("xq_max",         "X-ray q max (Å⁻¹)",          0.25,           0.01,    10.0,     0.01,    3,   "xray",      "Highest q of the X-ray curve"),
    ("xq_points",      "X-ray q points",             3000,           100,     100000,   100,     0,   "xray",      "Number of q values of the X-ray curve"),

    ("q_min",          "q min (Å⁻¹)",                0.001,          1e-4,    0.1,      0.001,   4,   "plot",      "Lowest q of the calculation grid"),
    ("q_max_factor",   "q max / (m·q_c)",            1.3,            1.0,     50.0,     0.1,     2,   "plot",      "Highest q of the grid, as a multiple of the target edge m·q_c"),
    ("q_points",       "q points",                   800,            50,      20000,    50,      0,   "plot",      "Number of q values (plots and optimizer use the same grid)"),
    ("R_scale",        "R axis",                     ("log", "linear"), None, None,   None,    None, "plot",      "Reflectivity axis: logarithmic or linear"),
    ("log_decades",    "Log range (decades)",        9,              1,       30,       1,       0,   "plot",      "Log axis: R is shown from its maximum down to its minimum, but at most this many decades"),
    ("z_pad",          "Vacuum / substrate shown (Å)", 50.0,         0.0,     10000.0,  10.0,    0,   "plot",      "Width of vacuum and substrate drawn in the V(z) plot"),
    ("theme",          "Theme",                      ("light", "dark"), None, None,   None,    None, "plot",      "Colors of the whole program and the plots; dark uses the colors of the program icon"),

    ("xray_unit",      "X-ray file: column 1 is",    ("θ (°)", "2θ (°)", "q (Å⁻¹)", "q (nm⁻¹)"), None, None, None, None, "data", "Meaning of the first column; θ and 2θ are turned into q with the X-ray wavelength λ"),
    ("neutron_unit",   "Neutron file: column 1 is",  ("θ (°)", "2θ (°)", "q (Å⁻¹)", "q (nm⁻¹)"), None, None, None, None, "data", "Meaning of the first column; θ and 2θ are turned into q with the neutron k"),
    ("xray_factor",    "X-ray points × factor",      1.0,            1e-9,    1e9,      0.1,     4,   "data",      "The measured intensities are multiplied by this (after the normalization)"),
    ("neutron_factor", "Neutron points × factor",    1.0,            1e-9,    1e9,      0.1,     4,   "data",      "The measured intensities are multiplied by this (after the normalization)"),
    ("xray_background",    "X-ray background",       0.0,            0.0,     1.0,      1e-6,    10,  "data",      "Added to the calculated X-ray R in plots and measured-curve fits"),
    ("neutron_background", "Neutron background",     0.0,            0.0,     1.0,      1e-6,    10,  "data",      "Added to the calculated neutron R in plots and measured-curve fits. ⟨R⟩ and the thickness search exclude it"),
    ("data_norm",      "Normalize measured",         ("max = 1", "as it is"), None, None, None, None, "data", "max = 1: counts are divided by their maximum, so they compare with R; as it is: the numbers of the file"),

    ("m",              "m",                          2.0,            1.01,    10.0,     0.1,     2,   "target",    "High reflectivity is wanted for 0 < q ≤ m·q_c"),
    ("target",         "Target ⟨R⟩",                 0.92,           0.05,    1.0,      0.005,   3,   "target",    "The search stops when ⟨R⟩ over (0, m·q_c] reaches this (filled from the reference table)"),

    ("N_start",        "N start",                    50,             2,       20000,    1,       0,   "search",    "First N tried (filled from the reference table)"),
    ("N_max",          "N max",                      150,            2,       20000,    1,       0,   "search",    "Largest N allowed (filled from the reference table)"),
    ("opt_params",     "Optimize",                   ("thickness of every layer", "polynomial coefficients", StackDescent.name), None, None, None, None, "search",
     "thickness of every layer: every element of each material's thickness array (user-determined mode) moves on its own, "
     "with the exact gradient from one extra pass of the recursion (roughness by the factor method). "
     "polynomial coefficients: few parameters d(t) = c0 + c1·t + …, gradient by finite differences. "
     "thickness per stack: fit shared periodic Bragg stacks (either growing up to Max stacks / N, or keeping a fixed number of stacks)"),
    ("stack_mode",     "Stack count mode",           ("up to max stacks", "fixed number of stacks"), None, None, None, None, "search",
     "Only for 'thickness per stack'. up to max stacks: starts with 1 stack at each N and splits up to Max stacks / N. "
     "fixed number of stacks: keeps exactly Fixed stacks periodic stacks at every N, optimizing both stack thicknesses "
     "and how periods are distributed among the stacks."),
    ("max_stacks",     "Max stacks / N",             8,              1,       500,      1,       0,   "search",
     "Only for 'thickness per stack'. In 'up to max stacks' mode, the largest number of stacks tried at each N; "
     "in 'fixed number of stacks' mode, the exact number of stacks kept in the structure (N start is raised to this if smaller)."),
    ("opt_order",      "Layer order",                ("thinner toward the substrate", "free"), None, None, None, None, "search",
     "In the layer search, sort thicknesses within each material. In the stack search, order complete stacks by total "
     "period thickness and project each material onto a non-increasing sequence so no material inverts across shared stack "
     "boundaries. The thinnest goes next to the substrate. Choose free to keep the order."),
    ("group_handicap", "Group handicap (%)",         5.0,            0.0,     50.0,     0.5,     1,   "search",
     "Only for 'thickness of every layer'. The target and final result use a grouped copy of the working thicknesses. "
     "For each material the grouping starts from the top: "
     "the first layer opens a group, the following layers that differ from it by less than this % of its thickness join it, "
     "all get the median thickness of the group, the next layer opens a new group. The plot shows the working layers "
     "while the search is running. 0 = no grouping"),
    ("growth",         "N growth ×",                 1.15,           1.01,    3.0,      0.05,    2,   "search",    "N is multiplied by this when a stage ends without reaching the target"),
    ("max_iter",       "Max iterations / N",         150,            5,       5000,     10,      0,   "search",    "Gradient-descent iterations allowed for one N"),
    ("step",           "Adam step (Å)",              2.0,            0.01,    50.0,     0.5,     2,   "search",    "How far every parameter (layer thickness or coefficient) moves in one iteration (at the start)"),
    ("d_min",          "Min layer d (Å)",            10.0,           0.0,     100.0,    1.0,     1,   "search",    "Layers thinner than this are penalized"),

    ("penalty_weight", "Thin-layer penalty weight",  10.0,           0.0,     1000.0,   1.0,     2,   "advanced",  "Weight of the d < d_min penalty in the loss"),
    ("h",              "Gradient probe h (Å)",       0.02,           1e-4,    5.0,      0.01,    4,   "advanced",  "Finite-difference probe for coefficients and stack widths when using slices"),
    ("step_decay",     "Step decay (iterations)",    100,            1,       1000000,  10,      0,   "advanced",  "step = step₀ / (1 + iteration / decay)"),
    ("beta1",          "Adam β1",                    0.9,            0.0,     0.9999,   0.01,    4,   "advanced",  "Memory of the gradient (momentum)"),
    ("beta2",          "Adam β2",                    0.999,          0.0,     0.99999,  0.001,   5,   "advanced",  "Memory of the squared gradient (step normalization)"),
    ("patience",       "Patience (iterations)",      20,             1,       10000,    1,       0,   "advanced",  "A stage ends after this many iterations without gain"),
    ("min_gain",       "Min ⟨R⟩ gain",               1e-5,           0.0,     0.1,      1e-5,    6,   "advanced",  "Smaller improvements of ⟨R⟩ do not count as gain"),
    ("N_start_factor", "N start = × reference",      0.7,            0.05,    10.0,     0.05,    2,   "advanced",  "N start filled as this factor × reference repeats when m changes"),
    ("N_max_factor",   "N max = × reference",        2.0,            0.1,     20.0,     0.1,     2,   "advanced",  "N max filled as this factor × reference repeats when m changes"),
    ("refresh_s",      "Refresh plots every (s)",    1.5,            0.1,     600.0,    0.5,     1,   "advanced",  "During optimization the plots are redrawn at most this often"),
]

GROUP_TITLES = {
    "structure": "Multilayer",
    "hybrid":    "Hybrid boundary",
    "interface": "Interfaces & random errors",
    "file":      "Structure file (.xlsx)",
    "beam":      "Neutron beam",
    "xray":      "X-ray beam",
    "plot":      "q grid & plots",
    "data":      "Measured curves (.xy)",
    "target":    "Supermirror target",
    "search":    "Search",
    "advanced":  "Advanced optimizer settings",
}
GROUP_NOTES = {                                             # shown as the tooltip of the group
    "hybrid":   "The boundary is shared by all material cards in Hybrid mode.",
    "interface": "σ and shape of each boundary belong to the medium below it: set them on the material cards; "
                 "the substrate's are here.",
    "file":      "Column A = material, column B = thickness in nm.",
    "data":      "As Multifitting writes it: column 1 = θ, 2θ or q, column 2 = intensity.",
}
REDRAW_GROUPS = ("structure", "interface", "beam", "xray", "plot", "data", "target")     # changing these recalculates the plots


# ==============================================================================
# Main window
# ==============================================================================
class MultilayerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Neutron Multilayer Reflectivity Designer")
        self.setWindowIcon(program_icon())
        self.resize(1650, 900)

        self.materials = []                                  # list of Material — the structure
        self.cards = []                                      # one LayerCard per material (same order)
        self.params = {}                                     # key -> entry widget, for every PARAMETERS row
        self.param_labels = {}                               # key -> QLabel, for dynamic labels (e.g. stack mode)
        self.reference = [row[:] for row in M_REFERENCE]     # editable copy of the reference table
        self.m = 2.0                                         # supermirror m
        self.running = False                                 # True while the optimizer loop runs
        self.mean_R = 0.0                                    # ⟨R⟩ of the structure shown in the plot
        self.rms_R = float("nan")                            # RMS deviation of the plotted curve from the target
        self.calc_seconds = 0.0                              # duration of the last plot update
        self.measured = {"xray": None, "neutron": None}      # measured curves: (file name, x[], y[]) or None
        self.native_style = QApplication.style().objectName() or "Fusion"   # Qt style of the light theme (the system one)

        # recalculate 150 ms after the last change (not on every keystroke)
        self.calc_timer = QTimer(self)
        self.calc_timer.setSingleShot(True)
        self.calc_timer.setInterval(150)
        self.calc_timer.timeout.connect(self.update_calculation)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QGridLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)
        for column in range(3):
            main_layout.setColumnStretch(column, 1)
        main_layout.setRowStretch(1, 1)
        main_layout.setRowStretch(2, 1)
        ignored = qenum(QSizePolicy, 'Policy', 'Ignored')
        preferred = qenum(QSizePolicy, 'Policy', 'Preferred')

        # ---- left: tabs + run controls ----
        left = QWidget()
        left.setSizePolicy(ignored, preferred)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.library = {}                                    # material library: {name: (potential, ε)}
        self.file_path = None                                # structure file currently loaded
        self.sheets = []                                     # its sheet names
        self.pages = [self.build_structure_tab(), self.build_file_tab(), self.build_beam_tab(),
                      self.build_optimizer_tab(), self.build_reference_tab()]
        for page, title in zip(self.pages, ["Structure", "File && library", "Beams && plots", "Optimizer",
                                            "Reference table"]):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.tabs.addTab(scroll, title)
        left_layout.addWidget(self.tabs, 1)

        run_row = QHBoxLayout()
        self.btn_start = QPushButton("▶ Start")
        self.btn_start.setToolTip("Start optimization from the mean thickness of each material in the current structure")
        self.btn_start.clicked.connect(lambda: self.start_optimization())
        self.btn_stop = QPushButton("■ Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(lambda: self.stop_optimization())
        run_row.addWidget(self.btn_start)
        run_row.addWidget(self.btn_stop)
        left_layout.addLayout(run_row)
        self.lbl_status = QLabel("Idle.")
        self.lbl_status.setObjectName("OptStatus")
        self.lbl_status.setWordWrap(True)
        left_layout.addWidget(self.lbl_status)
        main_layout.addWidget(left, 0, 0, 4, 1)

        # ---- right: plots ----
        self.plots = PlotPanel(main_layout, first_column=1, first_row=1)  # X-ray first, neutron second
        self.btn_xray = QPushButton()
        self.btn_xray.setFixedWidth(28)
        self.btn_xray.clicked.connect(lambda: self.set_xray_display(not want_display_xray))
        main_layout.addWidget(self.btn_xray, 0, 1, alignment=qenum(Qt, 'AlignmentFlag', 'AlignHCenter'))
        self.set_xray_display(want_display_xray)

        copy_controls = QWidget()
        copy_controls.setSizePolicy(ignored, preferred)
        copy_row = QHBoxLayout(copy_controls)
        copy_row.setContentsMargins(0, 0, 0, 0)
        copy_row.addStretch(1)
        self.btn_copy_mean = QPushButton("Copy ⟨R⟩")
        self.btn_copy_mean.setToolTip("Copy the mean neutron reflectivity shown on the plot")
        self.btn_copy_mean.clicked.connect(lambda: QApplication.clipboard().setText(f"{self.mean_R:.4f}"))
        self.btn_copy_mean.setEnabled(False)
        copy_row.addWidget(self.btn_copy_mean)
        self.btn_copy_rms = QPushButton("Copy RMS")
        self.btn_copy_rms.setToolTip("Copy the RMS deviation from the target shown on the plot")
        self.btn_copy_rms.clicked.connect(lambda: QApplication.clipboard().setText(f"{self.rms_R:.4f}"))
        self.btn_copy_rms.setEnabled(False)
        copy_row.addWidget(self.btn_copy_rms)
        copy_row.addStretch(1)
        main_layout.addWidget(copy_controls, 0, 2)

        hint = QLabel("Plots: mouse position under each plot · left-click = mark the curve value · drag = move · "
                      "wheel = zoom (over an axis: that axis only) · right-click = View All / Export (PNG, SVG, CSV) · "
                      "'A' corner button = full view again")
        hint.setObjectName("Formula")
        hint.setWordWrap(True)
        main_layout.addWidget(hint, 3, 1, 1, 2)

        # ---- connections of the parameter entries (special handlers first, then the redraw) ----
        self.params["N"].valueChanged.connect(self.on_repeats_changed)
        for key in ("hybrid_split", "hybrid_side", "hybrid_count", "hybrid_threshold"):
            widget = self.params[key]
            changed = widget.currentIndexChanged if isinstance(widget, QComboBox) else widget.valueChanged
            changed.connect(self.on_structure_changed)
        self.params["m"].valueChanged.connect(self.on_m_changed)
        self.params["energy"].valueChanged.connect(self.on_energy_changed)
        self.params["k"].valueChanged.connect(self.on_k_changed)
        self.params["E_x"].valueChanged.connect(self.on_xray_energy_changed)
        self.params["lambda_x"].valueChanged.connect(self.on_xray_wavelength_changed)
        for key in ("N_start_factor", "N_max_factor"):
            self.params[key].valueChanged.connect(lambda *_: self.on_m_changed(self.v("m")))
        self.params["file_order"].currentIndexChanged.connect(lambda *_: self.load_sheet())
        self.params["file_sigma"].valueChanged.connect(lambda *_: self.load_sheet())
        self.params["theme"].currentIndexChanged.connect(lambda *_: self.apply_theme())
        self.params["opt_params"].currentIndexChanged.connect(lambda *_: self.update_optimizer_controls())
        self.params["stack_mode"].currentIndexChanged.connect(lambda *_: self.update_optimizer_controls())
        self.setAcceptDrops(True)                            # an .xlsx can be dropped anywhere on the window
        self.reload_library()
        for key, label, start, lo, hi, step, dec, group, tip in PARAMETERS:
            if group in REDRAW_GROUPS:
                widget = self.params[key]
                changed = widget.currentIndexChanged if isinstance(widget, QComboBox) else widget.valueChanged
                changed.connect(self.schedule_update)

        # default structure: Ni / Ti, linear thickness laws
        self.add_material(Material("Ni", NI_POTENTIAL, linear=(40.0, 200.0), epsilon=EPS_NI, sigma=3.0))
        self.add_material(Material("Ti", -0.0490, linear=(40.0, 200.0), epsilon=EPS_TI, sigma=3.0))
        self.on_m_changed(self.v("m"))
        self.update_optimizer_controls()
        self.apply_theme()
        QTimer.singleShot(50, self.update_calculation)

    # ------------------------------------------------------------------ parameters
    def v(self, key):
        """Current value of a parameter entry (text for a choice list)."""
        widget = self.params[key]
        return widget.currentText() if isinstance(widget, QComboBox) else widget.value()

    def set_v(self, key, value):
        """Set a parameter entry without triggering its own handlers."""
        widget = self.params[key]
        widget.blockSignals(True)
        widget.setValue(value)
        widget.blockSignals(False)

    def build_group(self, group):
        """Group box with one label and one entry per row for the narrow settings column."""
        box = QGroupBox(GROUP_TITLES[group])
        box.setToolTip(GROUP_NOTES.get(group, ""))
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)
        grid.setColumnStretch(0, 1)
        rows = [p for p in PARAMETERS if p[7] == group]
        for i, (key, label, start, lo, hi, step, dec, _, tip) in enumerate(rows):
            if isinstance(start, tuple):
                widget = QComboBox()
                widget.addItems(start)
            elif dec == 0:
                widget = QSpinBox()
                widget.setRange(int(lo), int(hi))
                widget.setSingleStep(int(step))
                widget.setValue(int(round(start)))
            else:
                widget = QDoubleSpinBox()
                widget.setDecimals(dec)
                widget.setRange(lo, hi)
                widget.setSingleStep(step)
                widget.setValue(start)
            widget.setToolTip(tip)
            widget.setMaximumWidth(150 if isinstance(widget, QComboBox) else 125)
            text = QLabel(label + ":")
            text.setToolTip(tip)
            text.setWordWrap(True)
            grid.addWidget(text, i, 0)
            grid.addWidget(widget, i, 1)
            self.params[key] = widget
            self.param_labels[key] = text
        return box, grid

    def add_full_row(self, grid, widget):
        grid.addWidget(widget, grid.rowCount(), 0, 1, 2)

    # ------------------------------------------------------------------ tabs
    def build_structure_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        box, _ = self.build_group("structure")
        layout.addWidget(box)
        box, grid = self.build_group("interface")
        self.lbl_slices = QLabel("")
        self.lbl_slices.setObjectName("Formula")
        self.lbl_slices.setWordWrap(True)
        self.add_full_row(grid, self.lbl_slices)
        layout.addWidget(box)
        self.hybrid_box, grid = self.build_group("hybrid")
        self.lbl_hybrid_boundary = QLabel()
        self.lbl_hybrid_boundary.setWordWrap(True)
        self.lbl_hybrid_boundary.setObjectName("Formula")
        self.add_full_row(grid, self.lbl_hybrid_boundary)
        layout.addWidget(self.hybrid_box)
        self.hybrid_box.hide()
        layout.addWidget(self.build_materials_box())
        layout.addStretch(1)
        return page

    def build_file_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        box, grid = self.build_group("file")
        self.drop_zone = DropZone("Drop an .xlsx structure file here (or anywhere on the window)")
        self.drop_zone.file_dropped.connect(self.open_structure_file)
        self.add_full_row(grid, self.drop_zone)
        row = QHBoxLayout()
        btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(lambda: self.browse_structure_file())
        row.addWidget(btn_browse)
        row.addWidget(QLabel("Sheet:"))
        self.cmb_sheet = QComboBox()
        self.cmb_sheet.currentIndexChanged.connect(lambda *_: self.load_sheet())
        row.addWidget(self.cmb_sheet, 1)
        grid.addLayout(row, grid.rowCount(), 0, 1, 2)
        self.lbl_file = QLabel("No file loaded. The rows become the distinct materials in table order, each with its "
                               "thickness in every period (neighbouring equal rows are merged); N = number of periods.")
        self.lbl_file.setObjectName("Formula")
        self.lbl_file.setWordWrap(True)
        self.add_full_row(grid, self.lbl_file)
        layout.addWidget(box)

        box = QGroupBox("Material library")
        box.setToolTip(f"One text file per material in {LIBRARY_DIR.name}/ (row 1: V in µeV, row 2: ε real imaginary)")
        lib = QVBoxLayout(box)
        self.lib_table = QTableWidget(0, 4)
        self.lib_table.setHorizontalHeaderLabels(["Material", "V (µeV)", "ε real", "ε imag"])
        self.lib_table.horizontalHeader().setSectionResizeMode(qenum(QHeaderView, 'ResizeMode', 'Stretch'))
        self.lib_table.setEditTriggers(qenum(QAbstractItemView, 'EditTrigger', 'NoEditTriggers'))
        lib.addWidget(self.lib_table, 1)
        media = QGridLayout()
        media.addWidget(QLabel("Ambient:"), 0, 0)
        self.cmb_ambient = QComboBox()
        self.cmb_ambient.currentIndexChanged.connect(lambda *_: self.use_library_medium("ambient"))
        media.addWidget(self.cmb_ambient, 0, 1)
        media.addWidget(QLabel("Substrate:"), 1, 0)
        self.cmb_substrate = QComboBox()
        self.cmb_substrate.currentIndexChanged.connect(lambda *_: self.use_library_medium("substrate"))
        media.addWidget(self.cmb_substrate, 1, 1)
        btn_reload = QPushButton("Reload library")
        btn_reload.clicked.connect(lambda: self.reload_library())
        media.addWidget(btn_reload, 2, 0, 1, 2)
        lib.addLayout(media)
        layout.addWidget(box, 1)
        return page

    def build_beam_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        box, grid = self.build_group("beam")
        self.lbl_beam = QLabel("")
        self.lbl_beam.setObjectName("Formula")
        self.lbl_beam.setWordWrap(True)
        self.add_full_row(grid, self.lbl_beam)
        layout.addWidget(box)
        box, grid = self.build_group("xray")
        self.lbl_xray = QLabel("")
        self.lbl_xray.setObjectName("Formula")
        self.lbl_xray.setWordWrap(True)
        self.add_full_row(grid, self.lbl_xray)
        layout.addWidget(box)
        layout.addWidget(self.build_footprint_group())
        box, _ = self.build_group("plot")
        layout.addWidget(box)
        box, grid = self.build_group("data")
        measured_controls = QVBoxLayout()
        self.data_labels = {}
        for which, title in (("xray", "X-ray"), ("neutron", "neutron")):
            column = QVBoxLayout()
            zone = DropZone(f"Drop the measured {title} curve here (.xy)", CURVE_FILES)
            zone.setMinimumHeight(55)
            zone.file_dropped.connect(lambda path, w=which: self.load_measured(w, path))
            column.addWidget(zone)
            buttons = QGridLayout()
            actions = (
                ("Browse…", self.browse_measured, "Choose the file"),
                ("Fit q range", self.fit_q_to_measured, "Extend the q axis to the last measured point"),
                ("Set background", self.background_from_measured,
                 "Set the background to the smallest measured value above 0 (one detector count)"),
                ("Clear", self.clear_measured, "Remove the measured points from the plot"),
            )
            for i, (text, action, tip) in enumerate(actions):
                button = QPushButton(text)
                button.setToolTip(tip)
                button.clicked.connect(lambda _=False, a=action, w=which: a(w))
                buttons.addWidget(button, i // 2, i % 2)
            column.addLayout(buttons)
            label = QLabel("No file.")
            label.setObjectName("Formula")
            label.setWordWrap(True)
            column.addWidget(label)
            self.data_labels[which] = label
            measured_controls.addLayout(column)
        grid.addLayout(measured_controls, grid.rowCount(), 0, 1, 2)
        layout.addWidget(box)
        layout.addStretch(1)
        return page

    def build_footprint_group(self):
        box = QGroupBox("Beam footprint")
        box.setToolTip("The intercepted beam fraction scales the plotted reflectivity and measured-curve fits. "
                       "The supermirror target uses reflectivity of the coating itself.")
        grid = QGridLayout(box)
        grid.setColumnStretch(0, 1)
        beams = ("xray", "neutron")
        for column, title in enumerate(("X-rays", "Neutrons"), start=1):
            grid.addWidget(QLabel(title), 0, column)
        for row, (key, title, start, lo, hi, step, decimals, tip) in enumerate(FOOTPRINT_PARAMETERS, start=1):
            label = QLabel(title)
            label.setWordWrap(True)
            label.setToolTip(tip)
            grid.addWidget(label, row, 0)
            for column, beam in enumerate(beams, start=1):
                entry = number_entry(lo, hi, step, decimals, 100, tip)
                entry.setValue(start)
                entry.valueChanged.connect(self.schedule_update)
                grid.addWidget(entry, row, column)
                self.params[f"{beam}_footprint_{key}"] = entry
        return box

    def build_optimizer_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        fit_box = QGroupBox("Fit measured reflectivity")
        fit_grid = QGridLayout(fit_box)
        self.fit_beam = QComboBox()
        self.fit_beam.addItem("Neutrons", "neutron")
        self.fit_beam.addItem("X-rays", "xray")
        fit_grid.addWidget(QLabel("Measured curve"), 0, 0)
        fit_grid.addWidget(self.fit_beam, 0, 1)
        self.fit_scale = QComboBox()
        self.fit_scale.addItem("Log₁₀(R)", True)
        self.fit_scale.addItem("Linear R", False)
        self.fit_scale.setToolTip("Logarithmic fits use positive measured reflectivities. Linear fits include zero.")
        fit_grid.addWidget(QLabel("Error scale"), 1, 0)
        fit_grid.addWidget(self.fit_scale, 1, 1)
        self.fit_sigma_mode = QComboBox()
        self.fit_sigma_mode.addItem("Shared across layers", False)
        self.fit_sigma_mode.addItem("Individual by layer", True)
        self.fit_sigma_mode.setToolTip("Fit one σ for all coating layers, or one per layer. The substrate has its own σ.")
        self.fit_sigma_mode.currentIndexChanged.connect(self.on_fit_sigma_mode_changed)
        fit_grid.addWidget(QLabel("Layer σ"), 2, 0)
        fit_grid.addWidget(self.fit_sigma_mode, 2, 1)
        self.fit_parameters = QComboBox()
        self.fit_parameters.addItem("Roughness", (True, "fixed"))
        self.fit_parameters.addItem("Shared drift only", (False, "shared"))
        self.fit_parameters.addItem("Drift by material only", (False, "individual"))
        self.fit_parameters.addItem("Roughness + shared drift", (True, "shared"))
        self.fit_parameters.addItem("Roughness + drift by material", (True, "individual"))
        self.fit_parameters.setSizeAdjustPolicy(qenum(QComboBox, 'SizeAdjustPolicy', 'AdjustToMinimumContentsLengthWithIcon'))
        self.fit_parameters.setToolTip("Fit one linear drift for all coating materials or one drift per material. "
                                       "Without drift fitting, the values in the material cards are used.")
        fit_grid.addWidget(QLabel("Parameters"), 3, 0)
        fit_grid.addWidget(self.fit_parameters, 3, 1)
        self.fit_drift_bound = number_entry(10**-DRIFT_DECIMALS, 0.5, 0.01, DRIFT_DECIMALS, 100,
                                           "Search both signs of the linear drift within this limit.")
        self.fit_drift_bound.setValue(DEFAULT_DRIFT_BOUND)
        fit_grid.addWidget(QLabel("Drift bound (%/period)"), 4, 0)
        fit_grid.addWidget(self.fit_drift_bound, 4, 1)
        self.fit_parameters.currentIndexChanged.connect(self.update_fit_controls)
        self.update_fit_controls()
        self.fit_budget = QSpinBox()
        self.fit_budget.setRange(1, 10000)
        self.fit_budget.setValue(600)
        fit_grid.addWidget(QLabel("Max evaluations"), 5, 0)
        fit_grid.addWidget(self.fit_budget, 5, 1)
        fit_button = QPushButton("Fit reflectivity")
        fit_button.setToolTip(f"Roughness fits start at σ = {FIT_START_SIGMA:g} Å and a pure erf profile. "
                              "Drift fits start at zero. Nominal layer thicknesses are held fixed.")
        fit_button.clicked.connect(self.start_roughness_fit)
        fit_grid.addWidget(fit_button, 6, 0, 1, 2)
        layout.addWidget(fit_box)

        box, grid = self.build_group("target")
        self.lbl_reference = QLabel("")
        self.lbl_reference.setObjectName("Formula")
        self.lbl_reference.setWordWrap(True)
        self.add_full_row(grid, self.lbl_reference)
        layout.addWidget(box)
        box, grid = self.build_group("search")
        btn_hm = QPushButton("Apply Hayter–Mook profile")
        btn_hm.setToolTip("Set all materials to a q⁴-law supermirror profile for the current m")
        btn_hm.clicked.connect(lambda: self.set_hayter_mook())
        self.add_full_row(grid, btn_hm)
        layout.addWidget(box)
        box, _ = self.build_group("advanced")
        layout.addWidget(box)
        layout.addStretch(1)
        return page

    def build_reference_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        note = QLabel("Typical total layer count and reflectivity of real supermirrors. When m changes, "
                      "Target ⟨R⟩ = R low, N start and N max are filled from this table "
                      "(layers interpolated log-log, R linearly; the last row pair is extended above).")
        note.setObjectName("Formula")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.ref_table = QTableWidget(0, 4)
        self.ref_table.setHorizontalHeaderLabels(["m", "Total layers", "R low", "R high"])
        self.ref_table.horizontalHeader().setSectionResizeMode(qenum(QHeaderView, 'ResizeMode', 'Stretch'))
        for row in self.reference:
            self.append_reference_row(row)
        self.ref_table.itemChanged.connect(self.read_reference_table)
        layout.addWidget(self.ref_table, 1)
        buttons = QHBoxLayout()
        btn_add = QPushButton("+ Add row")
        btn_add.clicked.connect(lambda: self.append_reference_row(["", "", "", ""]))
        btn_del = QPushButton("− Remove row")
        btn_del.setToolTip("Remove the selected row")
        btn_del.clicked.connect(lambda: self.remove_reference_row())
        buttons.addWidget(btn_add)
        buttons.addWidget(btn_del)
        layout.addLayout(buttons)
        self.lbl_ref_status = QLabel("")
        self.lbl_ref_status.setObjectName("Formula")
        layout.addWidget(self.lbl_ref_status)
        return page

    def build_materials_box(self):
        box = QGroupBox("Materials of the period")
        layout = QVBoxLayout(box)
        container = QWidget()
        container.setObjectName("CardsContainer")
        self.cards_layout = QVBoxLayout(container)
        self.cards_layout.setContentsMargins(2, 2, 2, 2)
        self.cards_layout.setSpacing(6)
        layout.addWidget(container)
        buttons = QHBoxLayout()
        btn_add = QPushButton("+ Add")
        btn_add.setToolTip("Add a material")
        btn_add.clicked.connect(lambda: self.add_material(Material("Layer", 0.100, linear=(50.0, 50.0), sigma=3.0)))
        btn_del = QPushButton("− Remove last")
        btn_del.setToolTip("Remove the last material")
        btn_del.clicked.connect(lambda: self.remove_card(self.cards[-1]) if self.cards else None)
        buttons.addWidget(btn_add)
        buttons.addWidget(btn_del)
        layout.addLayout(buttons)
        return box

    # ------------------------------------------------------------------ materials
    def add_material(self, material):
        material.individual_sigma = self.fit_sigma_mode.currentData()
        card = LayerCard(material, self.v("N"), colors["layers"][len(self.cards) % len(colors["layers"])],
                         self.library)
        card.changed.connect(self.on_structure_changed)
        card.remove_requested.connect(self.remove_card)
        card.file_dropped.connect(self.load_card_file)
        self.cards_layout.addWidget(card)
        self.materials.append(material)
        self.cards.append(card)
        self.on_structure_changed()

    def remove_card(self, card):
        self.materials.remove(card.material)
        self.cards.remove(card)
        self.cards_layout.removeWidget(card)
        card.setParent(None)
        card.deleteLater()
        self.on_structure_changed()

    def replace_structure(self, materials, N):
        """Remove all material cards and show the given materials instead, with N repeats."""
        for card in list(self.cards):
            self.remove_card(card)
        self.set_v("N", N)
        for material in materials:
            self.add_material(material)

    # ------------------------------------------------------------------ material library
    def reload_library(self):
        """Read materials/*.txt into self.library and show it in the table and the two pickers."""
        try:
            self.library = load_library()
        except Exception as error:                       # a malformed file: report, keep the old library
            self.lbl_file.setText(f"⚠ Material library could not be read: {error}")
            return
        self.lib_table.setRowCount(0)
        for name, (potential, epsilon) in self.library.items():
            r = self.lib_table.rowCount()
            self.lib_table.insertRow(r)
            for c, text in enumerate([name, f"{potential:.4f}", f"{epsilon.real:.9f}", f"{epsilon.imag:.4e}"]):
                self.lib_table.setItem(r, c, QTableWidgetItem(text))
        for combo in (self.cmb_ambient, self.cmb_substrate):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(["— keep the entries —"] + list(self.library))
            combo.blockSignals(False)
        for card in self.cards:                              # the name lists of the material cards
            card.set_library(self.library)

    def use_library_medium(self, which):
        """Fill V and ε of the ambient or the substrate (Structure tab) from the chosen library material."""
        combo = self.cmb_ambient if which == "ambient" else self.cmb_substrate
        if combo.currentIndex() <= 0:
            return
        potential, epsilon = self.library[combo.currentText()]
        prefix = ("V_vac", "eps_vac") if which == "ambient" else ("V_sub", "eps_sub")
        self.params[prefix[0]].setValue(potential)
        self.params[prefix[1] + "_re"].setValue(epsilon.real)
        self.params[prefix[1] + "_im"].setValue(epsilon.imag)

    # ------------------------------------------------------------------ structure file
    def browse_structure_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Structure file", "", "Excel files (*.xlsx)")
        if path:
            self.open_structure_file(path)

    def open_structure_file(self, path):
        """List the sheets of a dropped / chosen .xlsx file and load the first sheet that has layers."""
        try:
            sheets = sheet_names(path)
        except ImportError:
            self.lbl_file.setText("⚠ Reading .xlsx files needs the openpyxl package:  pip install openpyxl")
            return
        except Exception as error:
            self.lbl_file.setText(f"⚠ Cannot read {path}: {error}")
            return
        self.file_path = path
        self.sheets = [name for name, _ in sheets]
        self.cmb_sheet.blockSignals(True)
        self.cmb_sheet.clear()
        self.cmb_sheet.addItems([f"{name}   ({n} layers)" for name, n in sheets])
        first_with_layers = next((i for i, (_, n) in enumerate(sheets) if n > 0), 0)
        self.cmb_sheet.setCurrentIndex(first_with_layers)
        self.cmb_sheet.blockSignals(False)
        self.load_sheet()

    def load_sheet(self):
        """Replace the current structure by the chosen sheet, converted to a periodic one: the distinct materials
        in table order, each with its thickness in every period (user mode), N = number of periods."""
        if not self.file_path or not self.sheets or self.running:
            return
        sheet = self.sheets[self.cmb_sheet.currentIndex()]
        file_name = self.file_path.replace("\\", "/").split("/")[-1]
        rows = read_layers(self.file_path, sheet)
        if not rows:
            self.lbl_file.setText(f"⚠ Sheet '{sheet}' of {file_name} has no rows with a material and a thickness.")
            return
        try:
            materials, N, merged = periodic_materials(rows, self.library, self.v("file_sigma"),
                                                      first_row_is_top=self.v("file_order").startswith("top"))
        except KeyError as missing:
            self.lbl_file.setText(f"⚠ No library file for: {missing.args[0]}. Add materials/<name>.txt "
                                  f"(row 1: V in µeV, row 2: ε real imaginary) and press Reload library.")
            return
        self.replace_structure(materials, N)
        zeros = sum(int(np.sum(m.user == 0)) for m in materials)
        self.lbl_file.setText(
            f"Loaded sheet '{sheet}' of {file_name}: {len(rows)} rows ({sum(d for _, d in rows):.1f} nm) → "
            f"materials [{', '.join(m.name for m in materials)}] × N = {N} periods"
            + (f", {merged} neighbouring equal rows merged" if merged else "")
            + (f", {zeros} missing layers set to 0" if zeros else "")
            + f". First row = {self.v('file_order')}.")
        self.tabs.setCurrentIndex(0)                         # show the material cards

    def load_card_file(self, card, path):
        """A file dropped on a card in user mode: that material's thickness in every period; N follows."""
        file_name = path.replace("\\", "/").split("/")[-1]
        try:
            values = read_thickness_file(path, card.material.name, self.v("file_order").startswith("top"))
        except ImportError:
            card.lbl_user.setText("⚠ Reading .xlsx files needs the openpyxl package:  pip install openpyxl")
            return
        except (KeyError, ValueError) as problem:
            card.lbl_user.setText(f"⚠ {file_name}: {problem.args[0]}")
            return
        card.material.user = 10.0 * np.array(values)        # nm -> Å
        card.material.mode = "user"
        self.params["N"].setValue(len(values))               # the number of periods follows the file
        card.show_material()
        card.lbl_user.setText(f"{len(values)} values from {file_name} (top period first).")
        self.schedule_update()

    def dragEnterEvent(self, event):
        if dropped_path(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = dropped_path(event)
        if path:
            event.acceptProposedAction()
            self.open_structure_file(path)

    def update_hybrid_boundary(self):
        hybrid = [card for card in self.cards if card.material.mode == "hybrid"]
        self.hybrid_box.setVisible(bool(hybrid))
        if not hybrid:
            return

        N = self.v("N")
        substrate_side = self.v("hybrid_side") == "Substrate"
        use_threshold = self.v("hybrid_split") == "Period thickness"
        self.params["hybrid_count"].setEnabled(not use_threshold)
        self.params["hybrid_threshold"].setEnabled(use_threshold)
        if use_threshold:
            count, reentry = hybrid_period_limit(self.materials, N, self.v("hybrid_threshold"), substrate_side)
        else:
            count, reentry = min(self.v("hybrid_count"), N), False
        side = "substrate" if substrate_side else "surface"
        summary = f"Stack: {count} of {N} periods from the {side}."
        if reentry:
            summary += " The stack section must touch the selected side."
        self.lbl_hybrid_boundary.setText(summary)
        for card in hybrid:
            mat = card.material
            if (mat.hybrid_repeats, mat.hybrid_periods, mat.hybrid_substrate) != (N, count, substrate_side):
                mat.set_hybrid_boundary(N, count, substrate_side)
                card.show_hybrid_sections()
                card.draw_graph()

    def on_structure_changed(self, *_):
        self.update_hybrid_boundary()
        self.schedule_update()

    def on_repeats_changed(self, N):
        for card in self.cards:
            card.n_repeats = N
        self.update_hybrid_boundary()
        for card in self.cards:
            if card.material.mode == "stack":
                card.show_stack_groups()
            card.draw_graph()

    def show_structure(self, N):
        """Put N and all material values (e.g. changed by the optimizer) into the entries, then recalculate."""
        self.set_v("N", N)
        for card in self.cards:
            card.n_repeats = N
        self.update_hybrid_boundary()
        for card in self.cards:
            card.show_material()
        self.update_calculation()

    # ------------------------------------------------------------------ beam: E <-> k
    def on_energy_changed(self, E):
        self.set_v("k", k_from_energy(E))

    def on_k_changed(self, k):
        self.set_v("energy", energy_from_k(k))

    def on_xray_energy_changed(self, E):
        self.set_v("lambda_x", xray_wavelength(E))

    def on_xray_wavelength_changed(self, wavelength):
        self.set_v("E_x", xray_energy(wavelength))

    # ------------------------------------------------------------------ measured curves (.xy)
    def load_measured(self, which, path):
        """Read a measured curve for the X-ray ('xray') or the neutron ('neutron') plot."""
        file_name = path.replace("\\", "/").split("/")[-1]
        try:
            x, y = read_xy(path)
        except (OSError, ValueError) as problem:
            self.data_labels[which].setText(f"⚠ {file_name}: {problem}")
            return
        self.measured[which] = (file_name, x, y)
        self.schedule_update()

    def browse_measured(self, which):
        path, _ = QFileDialog.getOpenFileName(self, "Measured curve", "",
                                              "Curves (*.xy *.dat *.txt *.csv);;All files (*)")
        if path:
            self.load_measured(which, path)

    def clear_measured(self, which):
        self.measured[which] = None
        self.data_labels[which].setText("No file.")
        self.schedule_update()

    def measured_curve(self, which):
        """The measured curve as (q[], R[]) on the axes of the plot, or None.
        Column 1 -> q:  q = 2k·sin θ  (θ = column 1, or column 1 / 2 for 2θ),  or q itself.
        Column 2 -> R:  divided by its maximum ("max = 1") and multiplied by the factor."""
        if self.measured[which] is None:
            return None
        _, x, y = self.measured[which]
        k = 2 * np.pi / self.v("lambda_x") if which == "xray" else self.v("k")
        unit = self.v(f"{which}_unit")
        if unit == "θ (°)":
            q = q_from_angle(x, k)
        elif unit == "2θ (°)":
            q = q_from_angle(x / 2.0, k)
        elif unit == "q (Å⁻¹)":
            q = x
        else:                                               # q in nm⁻¹
            q = x / 10.0
        R = y / y.max() if self.v("data_norm") == "max = 1" and y.max() > 0 else y
        return q, R * self.v(f"{which}_factor")

    def fit_q_to_measured(self, which):
        """Extend (or shrink) the q axis of this plot to the last measured point."""
        curve = self.measured_curve(which)
        if curve is None:
            return
        q_last = float(curve[0].max())
        if which == "xray":
            self.params["xq_max"].setValue(np.ceil(q_last * 1000) / 1000)          # rounded up: keeps the last point
        else:
            _, q_top, _ = self.target_edge()
            self.params["q_max_factor"].setValue(np.ceil(q_last / q_top * 100) / 100)

    def background_from_measured(self, which):
        """Background = the smallest measured value above 0, i.e. one detector count on the plot's scale."""
        curve = self.measured_curve(which)
        if curve is None or not np.any(curve[1] > 0):
            return
        self.params[f"{which}_background"].setValue(float(curve[1][curve[1] > 0].min()))

    def show_measured_info(self, which, curve, q_end):
        """Status line under a drop zone: points, range in the file and in q."""
        if curve is None:
            return
        name, x, _ = self.measured[which]
        q, R = curve
        text = (f"{name}: {x.size} points, column 1 = {x.min():g} … {x.max():g} {self.v(which + '_unit')}"
                f"  →  q = {q.min():.4f} … {q.max():.4f} Å⁻¹, R up to {R.max():.3g}")
        if q.max() > 1.001 * q_end:
            text += f"\n⚠ The plot ends at q = {q_end:.4f} Å⁻¹ — press 'Fit q range' to see all points."
        self.data_labels[which].setText(text)

    # ------------------------------------------------------------------ theme
    def apply_theme(self):
        """Light or dark: Qt stylesheet + palette, plot colors, material card colors."""
        name = self.v("theme")
        colors.clear()
        colors.update(THEMES[name])
        app = QApplication.instance()
        if colors["palette"]:                               # dark: Fusion style + dark palette
            app.setStyle("Fusion")
            palette = QPalette()
            for role, color in colors["palette"].items():
                palette.setColor(qenum(QPalette, 'ColorRole', role), QColor(color))
            disabled = qenum(QPalette, 'ColorGroup', 'Disabled')
            for role in ("WindowText", "Text", "ButtonText"):
                palette.setColor(disabled, qenum(QPalette, 'ColorRole', role), QColor(colors["disabled_text"]))
            app.setPalette(palette)
        else:                                               # light: the system style and palette
            app.setStyle(self.native_style)
            app.setPalette(app.style().standardPalette())
        app.setStyleSheet(colors["style"])

        self.plots.apply_theme()
        for i, card in enumerate(self.cards):
            card.set_color(colors["layers"][i % len(colors["layers"])])
        self.schedule_update()

    # ------------------------------------------------------------------ reference table
    def append_reference_row(self, values):
        self.ref_table.blockSignals(True)
        r = self.ref_table.rowCount()
        self.ref_table.insertRow(r)
        for c, value in enumerate(values):
            self.ref_table.setItem(r, c, QTableWidgetItem("" if value == "" else f"{value:g}"))
        self.ref_table.blockSignals(False)

    def remove_reference_row(self):
        if self.ref_table.currentRow() >= 0:
            self.ref_table.removeRow(self.ref_table.currentRow())
            self.read_reference_table()

    def read_reference_table(self, *_):
        """Table -> self.reference (complete rows only, sorted by m), then refill the target values."""
        rows = []
        for r in range(self.ref_table.rowCount()):
            cells = [self.ref_table.item(r, c) for c in range(4)]
            values = [safe_float(cell.text(), None) if cell else None for cell in cells]
            if None not in values and values[0] > 0 and values[1] > 0:
                rows.append(values)
        if len(rows) < 2:
            self.lbl_ref_status.setText("⚠ At least two complete rows are needed — table not applied.")
            return
        self.reference = sorted(rows)
        self.lbl_ref_status.setText(f"Applied: {len(rows)} rows.")
        self.on_m_changed(self.v("m"))

    # ------------------------------------------------------------------ target
    def target_edge(self):
        """Reference critical q and target edge m·q_c, both based on nickel."""
        q_c = critical_q(NI_POTENTIAL)
        return q_c, self.m * q_c, "Ni"

    def on_m_changed(self, value):
        self.m = float(value)
        layers, r_low, r_high = reference_for_m(self.m, self.reference)
        repeats = layers / max(len(self.materials), 1)
        self.set_v("target", round(r_low, 3))
        self.set_v("N_start", max(2, round(self.v("N_start_factor") * repeats)))
        self.set_v("N_max", max(3, int(np.ceil(self.v("N_max_factor") * repeats))))
        self.lbl_reference.setText(
            f"Reference for m = {self.m:.2f}: ~{layers:,.0f} layers (≈{repeats:,.0f} repeats), "
            f"R ≈ {100 * r_low:.0f}–{100 * r_high:.0f} %.")
        self.schedule_update()

    def interface(self, seed=None):
        """Interface object built from the entries of the 'Interfaces & random errors' group (another seed:
        another realization of the random errors)."""
        method = "slices" if self.v("rough_method").startswith("slices") else "factor"
        self.params["slice_d"].setEnabled(method == "slices")            # only the slices use it
        return Interface(method=method, slice_thickness=self.v("slice_d"), chaos=self.v("chaos"),
                         seed=self.v("seed") if seed is None else seed,
                         thickness_error=self.v("thick_error") / 100.0,
                         error_shape="uniform" if self.v("error_shape").startswith("uniform") else "gauss")

    def realization_count(self, interface):
        return self.v("realizations") if interface.thickness_error > 0 or interface.chaos > 0 else 1

    def ambient(self):
        """The medium above the stack as a Material (its σ is not used: the top layer's σ is the surface)."""
        return Material("ambient", self.v("V_vac"),
                        epsilon=complex(self.v("eps_vac_re"), self.v("eps_vac_im")))

    def substrate(self):
        """The substrate as a Material; its σ and profile describe the last boundary."""
        return Material("substrate", self.v("V_sub"),
                        epsilon=complex(self.v("eps_sub_re"), self.v("eps_sub_im")), sigma=self.v("sigma_sub"),
                        profile=(self.v("sub_erf"), self.v("sub_lin"), self.v("sub_exp")))

    def limit_slice_thickness(self, q_highest):
        """
        The largest slice thickness the entry accepts: d_max = π/(4·q_highest).
        Equal slices act as a grating with a false Bragg peak at q = 2π/d; with d ≤ d_max that peak lies
        beyond 8·q_highest, far outside the plots. A larger d in the entry is lowered to d_max.
        """
        d_max = max(np.floor(np.pi / (4.0 * q_highest) * 100.0) / 100.0, 0.05)    # rounded down to the entry's 0.01 Å
        entry = self.params["slice_d"]
        entry.blockSignals(True)                             # this calculation already uses the new value
        entry.setMaximum(d_max)
        entry.blockSignals(False)
        return d_max

    def slicing_summary(self, interface, d_max, q_highest):
        """Text: how many slices every kind of boundary gets (before chaos), and the largest d allowed."""
        if interface.method == "factor":
            text = ("Factor method: sharp layers; each boundary's reflection and transmission × the Fourier transform "
                    "of its profile (as Multifitting). Fast, no slices. Good while σ ≪ layer thickness; "
                    "for overlapping transitions use 'slices'.")
            if interface.chaos > 0:
                text += f"  Chaos: every boundary's σ varies by ±{100 * interface.chaos:.0f} %."
            return text
        media = [(f"{m.name or '—'} upper", m) for m in self.materials] + [("substrate", self.substrate())]
        N = self.v("N")
        parts = []
        for name, material in media:
            low = high = material.sigma
            if material.individual_sigma:
                widths = material.roughnesses(N)[material.thicknesses(N) > 0]
                if not widths.size:
                    continue
                low, high = widths.min(), widths.max()
            sigma = f"{low:g}" if low == high else f"{low:g}–{high:g}"
            min_slices = interface.n_slices(low, material.profile)
            max_slices = interface.n_slices(high, material.profile)
            sections = (min_slices or "sharp") if min_slices == max_slices else f"{min_slices}–{max_slices}"
            parts.append(f"{name} (σ {sigma} Å, {mix_text(material.profile)}): {sections}")
        text = (f"Slices per boundary (erf ±4σ, lin ±√3σ, exp ±7σ — the widest step used — cut into slices "
                f"≤ {interface.slice_thickness:g} Å):  " + "  ·  ".join(parts)
                + ".  The flat middle of every layer is one more slice."
                + f"  Largest d accepted for q up to {q_highest:.3f} Å⁻¹: {d_max:g} Å.")
        if interface.chaos > 0:
            text += f"  Chaos: every boundary's σ varies by ±{100 * interface.chaos:.0f} %, so these numbers vary too."
        return text

    def q_values(self, q_top):
        return q_grid(q_top, self.v("q_min"), self.v("q_max_factor"), self.v("q_points"))

    def measurement_footprint(self, which, q, k):
        settings = {key: self.v(f"{which}_footprint_{key}") for key, *_ in FOOTPRINT_PARAMETERS}
        return beam_footprint_factor(q, k, **settings)

    # ------------------------------------------------------------------ calculation + plots
    def set_xray_display(self, visible):
        global want_display_xray
        want_display_xray = visible
        self.centralWidget().layout().setColumnStretch(1, int(visible))
        for plot in (self.plots.xray, self.plots.epsilon):
            self.plots.box_of[plot].setVisible(visible)
        self.lbl_xray.setVisible(visible)
        self.data_labels["xray"].setVisible(visible)
        self.btn_xray.setText("−" if visible else "+")
        action = "Hide X-ray plots and pause calculation" if visible else "Show X-ray plots and resume calculation"
        self.btn_xray.setToolTip(action)
        self.btn_xray.setAccessibleName(action)
        self.schedule_update()

    def schedule_update(self, *_):
        self.calc_timer.start()

    def update_calculation(self):
        started = time.time()
        self.plots.clear_all(include_xray=want_display_xray)
        if not self.materials:
            self.btn_copy_mean.setEnabled(False)
            self.btn_copy_rms.setEnabled(False)
            return

        # ---- The visible plots' q grids set the largest slice thickness. ----
        N = self.v("N")
        target = self.v("target")
        q_c, q_top, qc_name = self.target_edge()
        q = self.q_values(q_top)
        q_highest = max(q[0], q[-1])
        if want_display_xray:
            q_x = np.linspace(self.v("q_min"), self.v("xq_max"), self.v("xq_points"))
            q_highest = max(q_highest, q_x[-1])
            wavelength = self.v("lambda_x")
            polarization = self.v("polarization")
            R_x_all = []
        d_max = self.limit_slice_thickness(q_highest)
        interface = self.interface()
        n_real = self.realization_count(interface)

        # ---- every random structure (seed, seed+1, …): METHOD 1 + METHOD 2.1 / 2.2 (the optimizer's calls) ----
        k = self.v("k")
        ambient, substrate = self.ambient(), self.substrate()
        R_all = []
        for i in range(n_real):
            it = self.interface(seed=self.v("seed") + i)
            potentials, thicknesses, roughness = build_stack(self.materials, N, ambient, substrate, it)
            R_all.append(neutron_reflectivity(potentials, thicknesses, q, roughness))
            if want_display_xray:
                epsilons, thicknesses_x, roughness_x = build_stack(self.materials, N, ambient, substrate, it,
                                                                  quantity="epsilon")
                R_x_all.append(xray_reflectivity(epsilons, thicknesses_x, q_x, wavelength, polarization, roughness_x))
        n_steps = len(potentials) - 2                        # layers or slices the reflectivity went through
        R_all = np.array(R_all)
        means = [mean_reflectivity(r, q, q_top) for r in R_all]
        self.mean_R, spread = float(np.mean(means)), float(np.std(means))
        R = R_all.mean(axis=0)                               # one structure: its curve; several: the mean curve
        self.rms_R = np.sqrt(mean_reflectivity((R - target) ** 2, q, q_top))
        self.btn_copy_mean.setEnabled(bool(np.isfinite(self.mean_R)))
        self.btn_copy_rms.setEnabled(bool(np.isfinite(self.rms_R)))
        rms_text = f"{self.rms_R:.4f}" if np.isfinite(self.rms_R) else "—"
        band = (np.percentile(R_all, 16, axis=0), np.percentile(R_all, 84, axis=0)) if n_real > 1 else None
        curve_label = "Parratt" if n_real == 1 else f"mean of {n_real} random structures"
        ok = self.mean_R >= target

        # ---- beam info lines ----
        theta_c, theta_top = glancing_angle(q_c, k), glancing_angle(q_top, k)
        self.lbl_beam.setText(
            f"λ = {2 * np.pi / k:.3f} Å   ·   v = {H_OVER_M * k / (2 * np.pi):.1f} m/s\n"
            f"θ_c {qc_name} = {theta_c:.3f}°   ·   θ at m·q_c = {theta_top:.3f}°")

        # ---- measured curves converted to q (None when no file is loaded) ----
        measured_n = self.measured_curve("neutron")
        self.show_measured_info("neutron", measured_n, q[-1])

        # ---- neutron R(q) ----
        panel, log_scale, decades = self.plots, self.v("R_scale") == "log", self.v("log_decades")
        a = panel.neutron
        footprint = self.measurement_footprint("neutron", q, k)
        footprint_applied = np.any(footprint < 1)
        panel.draw_reflectivity(a, q, R * footprint, k, colors["neutron"], log_scale, decades,
                                self.v("neutron_background"), measured_n,
                                self.measured["neutron"] and self.measured["neutron"][0],
                                band * footprint if band is not None else None,
                                curve_label + (" + footprint" if footprint_applied else ""))
        panel.add_range(a, 0.0, q_top, colors["range_ok"] if ok else colors["range_low"], colors["range_alpha"],
                        f"target range 0 … m·q<sub>c</sub> = {q_top:.4f} Å⁻¹")
        panel.add_vline(a, q_c, colors["q_c"], DASH, f"{qc_name} q<sub>c</sub> ({q_c:.4f} Å⁻¹)")
        panel.add_vline(a, q_top, colors["edge_line"], DOT, f"m·q<sub>c</sub> (m = {self.m:.2f})", width=1.4, alpha=1.0)
        panel.add_segment(a, 0.0, q_top, target, colors["target"], DASH, f"target ⟨R⟩ = {target:.3f}")
        n_layers = sum(int(np.sum(m.thicknesses(N) > 0)) for m in self.materials)     # layers really in the stack
        style_plot(a, colors["axes"],
                   f"Neutrons · E = {self.v('energy'):.3f} meV · N = {N} ({n_layers} layers)<br>"
                   f"{'Intrinsic ' if footprint_applied else ''}⟨R⟩(0…m·q<sub>c,Ni</sub>) = {self.mean_R:.4f}"
                   + (f" ± {spread:.4f}" if n_real > 1 else "") + f" {'✓' if ok else '✗'} (target {target:.3f})<br>"
                   f"RMS deviation from target = {rms_text}"
                   + (f" · {n_real} random structures, poisson noize {self.v('thick_error'):g} %" if n_real > 1 else ""),
                   Q_LABEL, "Reflectivity <i>R</i>")
        panel.place_legend(a, "lower left" if log_scale else "upper right")

        # ---- Graded neutron depth profile of the first structure (seed). ----
        potentials, thicknesses, _ = build_stack(self.materials, N, ambient, substrate, interface, graded=True)
        self.lbl_slices.setText(self.slicing_summary(interface, d_max, q_highest))
        panel.draw_profile(panel.potential, potentials, thicknesses, self.v("z_pad"), colors["potential"], ("V", "µeV"))
        how = (f"{n_steps} slices" if interface.method == "slices" else
               f"{n_steps} sharp layers × roughness factors · graded profile shown")
        style_plot(panel.potential, colors["axes"], f"Neutron potential <i>V</i>(z)<br>{how}",
                   Z_LABEL, "Potential <i>V</i> (µeV)")

        if want_display_xray:
            k_x = 2 * np.pi / wavelength
            densest = max(self.materials, key=lambda mat: 1.0 - mat.epsilon.real)
            q_cx = xray_critical_q(densest.epsilon, wavelength)
            self.lbl_xray.setText(
                f"k = {k_x:.4f} Å⁻¹   ·   θ_c {densest.name} = {glancing_angle(q_cx, k_x):.3f}° "
                f"(q_c = {q_cx:.4f} Å⁻¹)   ·   θ at q max = {glancing_angle(q_x[-1], k_x):.2f}°")
            measured_x = self.measured_curve("xray")
            self.show_measured_info("xray", measured_x, q_x[-1])
            R_x_all = np.array(R_x_all)
            footprint_x = self.measurement_footprint("xray", q_x, k_x)
            band_x = np.percentile(R_x_all, (16, 84), axis=0) * footprint_x if n_real > 1 else None
            a = panel.xray
            panel.draw_reflectivity(a, q_x, R_x_all.mean(axis=0) * footprint_x, k_x, colors["xray"], log_scale, decades,
                                    self.v("xray_background"), measured_x, self.measured["xray"] and self.measured["xray"][0],
                                    band_x, curve_label + (" + footprint" if np.any(footprint_x < 1) else ""))
            panel.add_vline(a, q_cx, colors["q_c"], DASH, f"{densest.name} q<sub>c</sub> ({q_cx:.4f} Å⁻¹)")
            style_plot(a, colors["axes"],
                       f"X-rays · λ = {wavelength:.4f} Å ({self.v('E_x'):.3f} keV)<br>"
                       f"{polarization}-polarization · same structure, ε from the cards", Q_LABEL, "Reflectivity <i>R</i>")
            panel.place_legend(a, "upper right")
            epsilons, thicknesses_x, _ = build_stack(self.materials, N, ambient, substrate, interface,
                                                     quantity="epsilon", graded=True)
            panel.draw_profile(panel.epsilon, (1.0 - epsilons.real) * 1e5, thicknesses_x, self.v("z_pad"),
                               colors["epsilon"], ("(1 − Re ε)·10⁵", ""))
            style_plot(panel.epsilon, colors["axes"], "X-ray permittivity: 1 − Re ε(z)", Z_LABEL, "(1 − Re ε) × 10<sup>5</sup>")
        self.calc_seconds = time.time() - started

    # ------------------------------------------------------------------ optimizer
    def update_fit_controls(self, *_):
        fit_sigma, drift_mode = self.fit_parameters.currentData() or (True, "fixed")
        self.fit_sigma_mode.setEnabled(fit_sigma)
        self.fit_drift_bound.setEnabled(drift_mode != "fixed")

    def on_fit_sigma_mode_changed(self, _index):
        individual = self.fit_sigma_mode.currentData()
        for card in self.cards:
            card.material.individual_sigma = individual
            card.show_layer_sigmas(card.material.thicknesses(card.n_repeats))
        self.schedule_update()

    def start_roughness_fit(self):
        if self.running:
            return
        if not self.materials:
            self.lbl_status.setText("Add a material before fitting reflectivity.")
            return
        which = self.fit_beam.currentData()
        beam = self.fit_beam.currentText()
        curve = self.measured_curve(which)
        if curve is None:
            self.lbl_status.setText(f"Load a measured curve for {beam.lower()} in Beams & plots before fitting.")
            return
        if which == "xray" and not want_display_xray:
            self.set_xray_display(True)
        self.calc_timer.stop()
        N = self.v("N")
        _, q_top, _ = self.target_edge()
        q_highest = max(self.v("q_min"), q_top * self.v("q_max_factor"))
        if want_display_xray:
            q_highest = max(q_highest, self.v("xq_max"))
        self.limit_slice_thickness(q_highest)
        interface = self.interface()
        logarithmic = self.fit_scale.currentData()
        individual = self.fit_sigma_mode.currentData()
        fit_sigma, drift_mode = self.fit_parameters.currentData()
        drift_bound = self.fit_drift_bound.value()
        fit_name = self.fit_parameters.currentText().lower()
        wavelength = self.v("lambda_x") if which == "xray" else None
        wave_number = 2 * np.pi / wavelength if wavelength is not None else self.v("k")
        footprint = self.measurement_footprint(which, curve[0], wave_number)
        scale = "log₁₀(R)" if logarithmic else "linear R"
        budget = self.fit_budget.value()

        def on_step(evaluations, best):
            self.lbl_status.setText(f"{beam} fit ({fit_name}) · {evaluations}/{budget} evaluations · "
                                    f"best RMS in {scale} = {best:.5g}")
            QApplication.processEvents()
            return self.running

        self.running = True
        self.set_inputs_enabled(False)
        self.btn_xray.setEnabled(False)
        self.lbl_status.setText(f"Fitting {fit_name} to {beam.lower()}…")
        try:
            result = fit_roughness(
                self.materials, N, self.ambient(), self.substrate(), interface, *curve,
                wavelength=wavelength, footprint=footprint,
                polarization=self.v("polarization"), background=self.v(f"{which}_background"),
                logarithmic=logarithmic, realizations=self.realization_count(interface),
                max_evaluations=budget, individual=individual, on_step=on_step,
                fit_sigma=fit_sigma, drift_mode=drift_mode, drift_bound=drift_bound,
            )
        except ValueError as problem:
            self.lbl_status.setText(str(problem))
            self.schedule_update()
            return
        finally:
            self.running = False
            self.set_inputs_enabled(True)
            self.btn_xray.setEnabled(True)

        if fit_sigma:
            for material, row in zip(self.materials, result.parameters[:-1]):
                material.sigma = float(row[0])
                material.profile = row[1:].copy()
            if result.layer_sigmas is not None:
                for material, values in zip(self.materials, result.layer_sigmas):
                    material.layer_sigmas = values
            for key, value in zip(("sigma_sub", "sub_erf", "sub_lin", "sub_exp"), result.parameters[-1]):
                self.set_v(key, float(value))
        drift_text = ""
        if result.thickness_drifts is not None:
            for material, slope in zip(self.materials, result.thickness_drifts):
                material.thickness_drift = slope
            slopes = (f"{result.thickness_drifts[0]:+.5f} (shared)" if drift_mode == "shared" else
                      ", ".join(f"{material.name} {material.thickness_drift:+.5f}" for material in self.materials))
            drift_text = f" · drift (%/period) {slopes}"
        self.show_structure(N)
        outcome = {"stopped": "Stopped", "limit": "Evaluation limit reached", "converged": "Fit complete"}[result.status]
        self.lbl_status.setText(f"{outcome} · {beam} · {result.points} points · {result.evaluations} evaluations · "
                                f"RMS in {scale}: {result.initial_rms:.5g} → {result.rms:.5g}{drift_text}")

    def update_optimizer_controls(self):
        """Enable only the search controls used by the chosen optimizer and stack mode."""
        mode = self.v("opt_params")
        is_array = mode == ArrayDescent.name
        is_stack = mode == StackDescent.name
        fixed_stacks = is_stack and self.v("stack_mode") == "fixed number of stacks"
        self.params["stack_mode"].setEnabled(is_stack)
        self.params["max_stacks"].setEnabled(is_stack)
        self.param_labels["max_stacks"].setText("Fixed stacks:" if fixed_stacks else "Max stacks / N:")
        self.params["group_handicap"].setEnabled(is_array)
        self.params["opt_order"].setEnabled(is_array or is_stack)

    def set_hayter_mook(self):
        q_c, _, _ = self.target_edge()
        hayter_mook_start(self.materials, self.m, q_c)
        self.show_structure(self.v("N"))

    def start_optimization(self):
        if not self.materials or self.running:
            return
        _, q_top, _ = self.target_edge()
        q = self.q_values(q_top)
        if not np.any(q <= q_top):
            self.lbl_status.setText("No q points in the target range. Lower q min before starting optimization.")
            return

        current_N = self.v("N")
        N_start = self.v("N_start")
        method = {cls.name: cls for cls in (ArrayDescent, GradientDescent, StackDescent)}[self.v("opt_params")]
        fixed_stacks = method is StackDescent and self.v("stack_mode") == "fixed number of stacks"
        if method is StackDescent:
            if fixed_stacks:
                N_start = max(N_start, self.v("max_stacks"))
            self.calc_timer.stop()
            q_highest = max(q[0], q[-1], self.v("xq_max") if want_display_xray else 0.0)
            self.limit_slice_thickness(q_highest)
        else:
            for material in self.materials:
                thicknesses = material.thicknesses(current_N)
                layers = thicknesses[thicknesses > 0]  # Nonpositive entries are absent from the stack.
                mean_thickness = layers.mean() if layers.size else 0.0
                if method is ArrayDescent:
                    material.user = np.full(N_start, mean_thickness)
                    material.mode = "user"
                else:
                    material.poly.fill(0.0)
                    material.poly[0] = mean_thickness
                    material.mode = "poly"
        interface = self.interface()
        gd = method(self.materials, N_start,
                    self.ambient(), self.substrate(), interface,
                    q, q_top,
                    step=self.v("step"), step_decay=self.v("step_decay"),
                    d_min=self.v("d_min"), penalty_weight=self.v("penalty_weight"),
                    h=self.v("h"), beta1=self.v("beta1"), beta2=self.v("beta2"),
                    sort_layers=self.v("opt_order").startswith("thinner"),
                    group_handicap=self.v("group_handicap"), current_N=current_N,
                    realizations=self.realization_count(interface))
        self.running = True
        self.set_inputs_enabled(False)
        if method is StackDescent:
            self.btn_xray.setEnabled(False)
        self.opt_started = time.time()
        self.last_refresh = 0.0

        try:
            status = optimize(gd, self.v("target"), N_start, max(self.v("N_max"), N_start),
                              self.v("growth"), self.v("max_iter"), self.v("patience"), self.v("min_gain"),
                              self.on_optimizer_step, max_stacks=self.v("max_stacks"),
                              fixed_stacks=fixed_stacks)
        finally:
            self.running = False
            self.set_inputs_enabled(True)
            if method is StackDescent:
                self.btn_xray.setEnabled(True)
        self.show_structure(gd.N)                      # recalculates -> self.mean_R of the final structure
        head = {"success": "✓ Target reached",
                "n_max": "✗ N max reached without meeting the target — best result of the last N kept",
                "stopped": "■ Stopped — best result of the current N kept"}[status]
        stacks = ""
        if method is StackDescent:
            counts_text = (f" ({'+'.join(str(int(c)) for c in gd.counts)} periods)"
                           if len(gd.counts) <= 10 else "")
            mode_note = " fixed" if fixed_stacks else ""
            stacks = f" · stacks = {len(gd.counts)}{mode_note}{counts_text}"
        self.lbl_status.setText(f"{head}: N = {gd.N} ({gd.N * len(self.materials)} layers){stacks}, "
                                f"⟨R⟩ = {self.mean_R:.4f} (target {self.v('target'):.3f}), "
                                f"RMS deviation from target = {self.rms_R:.4f}, "
                                f"{time.time() - self.opt_started:.0f} s, optimized: {gd.name}"
                                + (", different thicknesses: " + ", ".join(f"{mat.name} {count_groups(mat.user)}"
                                                                          for mat in self.materials)
                                   if isinstance(gd, ArrayDescent) else "") + ".")

    def on_optimizer_step(self, N, iteration, mean_R, best_R):
        """Called by optimize() every iteration. Returns False when Stop was pressed."""
        mode = self.v("opt_params")
        grouped = mode == ArrayDescent.name and self.v("group_handicap") > 0
        metric = "Grouped ⟨R⟩" if grouped else "⟨R⟩"
        stacks = f" · stacks = {len(self.materials[0].stack)}" if mode == StackDescent.name else ""
        self.lbl_status.setText(
            f"N = {N} ({N * len(self.materials)} layers){stacks} · iteration {iteration} · {metric} = {mean_R:.4f} "
            f"(best at this N {best_R:.4f}) → target {self.v('target'):.3f} · "
            f"{time.time() - self.opt_started:.0f} s")
        # redraw entries and plots now and then (a redraw takes as long as one reflectivity calculation)
        if time.time() - self.last_refresh > max(self.v("refresh_s"), 4 * self.calc_seconds):
            self.show_structure(N)
            self.last_refresh = time.time()
        QApplication.processEvents()                   # keep the window alive, let Stop be clicked
        return self.running

    def stop_optimization(self):
        self.running = False

    def set_inputs_enabled(self, enabled):
        """During optimization all tabs stay viewable but not editable; only Stop works."""
        for page in self.pages:
            page.setEnabled(enabled)
        self.btn_start.setEnabled(enabled)
        self.btn_stop.setEnabled(not enabled)

    def closeEvent(self, event):
        self.running = False
        super().closeEvent(event)
