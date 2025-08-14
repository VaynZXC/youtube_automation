from __future__ import annotations

import os
import sys
import math
from pathlib import Path
from typing import Dict, List, Tuple
import re

from PySide6 import QtCore, QtGui, QtWidgets


# -----------------------------
# Domain: Project status model
# -----------------------------
class ProjectStage:
    NOT_STARTED = 0  # folder only
    STORY = 1        # story prepared
    TTS = 2          # voiceover ready
    RENDER = 3       # final video ready


STAGE_TO_COLOR: Dict[int, QtGui.QColor] = {
    ProjectStage.NOT_STARTED: QtGui.QColor("#6b7280"),  # slate-500
    ProjectStage.STORY: QtGui.QColor("#9ca3af"),        # gray-400
    ProjectStage.TTS: QtGui.QColor("#f59e0b"),          # amber-500
    ProjectStage.RENDER: QtGui.QColor("#22c55e"),       # green-500
}


def parse_info_file(info_path: Path) -> Dict[str, str]:
    info: Dict[str, str] = {}
    if not info_path.exists():
        return info
    try:
        with info_path.open("r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    key, val = line.strip().split(":", 1)
                    info[key.strip().lower()] = val.strip().lower()
    except Exception:
        # tolerate malformed file
        pass
    return info


def detect_stage(project_dir: Path) -> Tuple[int, int]:
    """
    Returns (stage, percent) per project by inspecting files and info.txt
    Stage mapping:
      - RENDER if info 'render: complete' or an .mp4 exists in the folder
      - TTS    if info 'tts: complete'    or a .wav exists
      - STORY  if info 'story: complete'  or story.txt exists
      - NOT_STARTED otherwise
    Percent: 0/33/66/100
    """
    info = parse_info_file(project_dir / "info.txt")

    # Fast file heuristics
    has_mp4 = any(p.suffix.lower() == ".mp4" for p in project_dir.glob("*.mp4"))
    has_wav = any(p.suffix.lower() == ".wav" for p in project_dir.glob("*.wav"))
    has_story_txt = (project_dir / "story.txt").exists()

    def info_is(key: str, expected: str) -> bool:
        return info.get(key, "").startswith(expected)

    if info_is("render", "complete") or has_mp4:
        return ProjectStage.RENDER, 100
    if info_is("tts", "complete") or has_wav:
        return ProjectStage.TTS, 66
    if info_is("story", "complete") or has_story_txt:
        # Story stage does not contribute to overall progress (0/3 by default)
        return ProjectStage.STORY, 0
    return ProjectStage.NOT_STARTED, 0


# -----------------------------
# UI: Dot widget with pulse anim
# -----------------------------
class DotWidget(QtWidgets.QWidget):
    pulseChanged = QtCore.Signal()

    def __init__(self, diameter: int = 16, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._base_color = STAGE_TO_COLOR[ProjectStage.NOT_STARTED]
        self._diameter = diameter
        self._pulse = 0.0  # 0..1
        self.setFixedSize(diameter + 6, diameter + 6)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setToolTip("")

        # Soft glow
        glow = QtWidgets.QGraphicsDropShadowEffect(self)
        glow.setBlurRadius(18)
        glow.setColor(QtGui.QColor(255, 255, 255, 24))
        glow.setOffset(0, 0)
        self.setGraphicsEffect(glow)

        # Pulse animation (subtle scale/opacity)
        self._anim = QtCore.QPropertyAnimation(self, b"pulse")
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setDuration(1400)
        self._anim.setEasingCurve(QtCore.QEasingCurve.Type.InOutSine)
        self._anim.setLoopCount(-1)
        self._anim.start()

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(self._diameter + 6, self._diameter + 6)

    def getPulse(self) -> float:
        return self._pulse

    def setPulse(self, v: float) -> None:
        self._pulse = v
        self.pulseChanged.emit()
        self.update()

    pulse = QtCore.Property(float, getPulse, setPulse, notify=pulseChanged)

    def setStageColor(self, color: QtGui.QColor) -> None:
        self._base_color = color
        effect = self.graphicsEffect()
        if isinstance(effect, QtWidgets.QGraphicsDropShadowEffect):
            subtle = QtGui.QColor(color)
            subtle.setAlpha(42)
            effect.setColor(subtle)
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHints(
            QtGui.QPainter.RenderHint.Antialiasing | QtGui.QPainter.RenderHint.SmoothPixmapTransform
        )

        # Pulse scale 0.96..1.08
        scale = 0.96 + 0.12 * (0.5 - 0.5 * math.cos(self._pulse * math.tau))
        d = self._diameter * scale
        x = (self.width() - d) / 2
        y = (self.height() - d) / 2

        # Outer ring
        ring = QtGui.QPen(QtGui.QColor(255, 255, 255, 40))
        ring.setWidthF(max(1.0, d * 0.06))
        painter.setPen(ring)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QtCore.QRectF(x, y, d, d))

        # Fill
        grad = QtGui.QRadialGradient(self.rect().center(), d / 2)
        c1 = QtGui.QColor(self._base_color)
        c2 = QtGui.QColor(self._base_color)
        c1.setAlpha(255)
        c2.setAlpha(220)
        grad.setColorAt(0.0, c1)
        grad.setColorAt(1.0, c2)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QBrush(grad))
        painter.drawEllipse(QtCore.QRectF(x, y, d, d))


# ---------------------------------
# UI: Dashboard window + tray logic
# ---------------------------------
class DashboardWindow(QtWidgets.QWidget):
    directoryChanged = QtCore.Signal()

    def __init__(self, final_dir: Path, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._final_dir = final_dir
        self._dot_size = 16
        self._dots: List[DotWidget] = []
        self._watcher = QtCore.QFileSystemWatcher(self)
        self._project_info_paths: List[str] = []
        self._dragging = False
        self._drag_offset = QtCore.QPoint(0, 0)
        self._cols_hint = 10

        # Window chrome
        self.setWindowTitle("YouTubeStory Monitor")
        # Frameless and draggable
        self.setWindowFlag(QtCore.Qt.WindowType.FramelessWindowHint, True)
        self.setWindowFlag(QtCore.Qt.WindowType.Tool, True)
        self.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint, False)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumSize(420, 120)

        # Header
        self._title = QtWidgets.QLabel("Проекты")
        self._title.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        font = self._title.font()
        font.setPointSize(max(12, font.pointSize() + 4))
        self._title.setFont(font)

        self._summary = QtWidgets.QLabel("")
        self._summary.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)

        # Header controls
        self._btn_hide = QtWidgets.QToolButton()
        self._btn_hide.setText("–")
        self._btn_close = QtWidgets.QToolButton()
        self._btn_close.setText("×")
        ctrl_style = (
            "QToolButton { color:#e5e7eb; background: rgba(255,255,255,0.04);"
            " border:1px solid #3b414b; border-radius:10px; padding:2px 8px; }"
            "QToolButton:hover { background: rgba(255,255,255,0.08);}"
            "QToolButton:pressed { background: rgba(0,0,0,0.25);}"
        )
        self._btn_hide.setStyleSheet(ctrl_style)
        self._btn_close.setStyleSheet(ctrl_style)
        self._btn_hide.clicked.connect(self.hide)
        self._btn_close.clicked.connect(QtWidgets.QApplication.instance().quit)

        header = QtWidgets.QHBoxLayout()
        header.addWidget(self._title)
        header.addStretch(1)
        header.addWidget(self._summary)
        header.addSpacing(8)
        header.addWidget(self._btn_hide)
        header.addWidget(self._btn_close)

        # Grid for dots (minimal style)
        self._grid = QtWidgets.QGridLayout()
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(10)

        # Progress bar (animated)
        self._progress = QtWidgets.QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setTextVisible(True)
        self._progress.setFormat("%p%")
        self._progress.setFixedHeight(22)
        self._progress.setStyleSheet(
            "QProgressBar { background-color: #1f2329; border: 1px solid #2b313a;"
            " border-radius: 9px; color: #e5e7eb; text-align: center; padding: 2px; }"
            "QProgressBar::chunk { background-color: #22c55e; border-radius: 8px; }"
        )
        self._progress_anim: QtCore.QPropertyAnimation | None = None

        # Root layout + inner panel card
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        self._panel = QtWidgets.QWidget()
        self._panel.setObjectName("panel")
        panel_shadow = QtWidgets.QGraphicsDropShadowEffect(self._panel)
        panel_shadow.setBlurRadius(28)
        panel_shadow.setColor(QtGui.QColor(0, 0, 0, 180))
        panel_shadow.setOffset(0, 6)
        self._panel.setGraphicsEffect(panel_shadow)
        root.addWidget(self._panel)

        inner = QtWidgets.QVBoxLayout(self._panel)
        inner.setContentsMargins(16, 14, 16, 14)
        inner.addLayout(header)
        inner.addSpacing(8)
        inner.addLayout(self._grid, 1)
        inner.addSpacing(8)
        inner.addWidget(self._progress)

        # Panel style (rounded glass card)
        self._panel.setStyleSheet(
            "#panel {"
            "  background-color: rgba(18,20,24,0.94);"
            "  border: 1px solid #2a2f36;"
            "  border-radius: 14px;"
            "}"
            "QLabel { color: #e5e7eb; }"
        )

        # (buttons removed for minimal style)

        # Watch changes
        self._watcher.directoryChanged.connect(self._on_dir_changed)
        self._watcher.fileChanged.connect(self._on_file_changed)

        self.reload()
        self._start_watching()
        self._install_drag_filter()

    # --- Watching ---
    def _start_watching(self) -> None:
        # Reset watched targets
        self._watcher.removePaths(self._watcher.directories())
        self._watcher.removePaths(self._watcher.files())
        if self._final_dir.exists():
            self._watcher.addPath(str(self._final_dir))
        info_paths = []
        for p in sorted(self._final_dir.iterdir() if self._final_dir.exists() else []):
            if p.is_dir():
                info_file = p / "info.txt"
                if info_file.exists():
                    info_paths.append(str(info_file))
        if info_paths:
            self._watcher.addPaths(info_paths)
        self._project_info_paths = info_paths

    @QtCore.Slot(str)
    def _on_dir_changed(self, _path: str) -> None:
        self.reload()
        self._start_watching()

    @QtCore.Slot(str)
    def _on_file_changed(self, _path: str) -> None:
        # Some editors rewrite files → ensure re-add
        if _path not in self._watcher.files() and os.path.exists(_path):
            self._watcher.addPath(_path)
        self.reload()

    # --- Data/Render ---
    def reload(self) -> None:
        projects = [p for p in (self._final_dir.iterdir() if self._final_dir.exists() else []) if p.is_dir()]

        def _sort_key(path: Path) -> Tuple[int, str]:
            """Natural order by project number: 'project12 ...' → (12, name); others by name."""
            name = path.name
            m = re.match(r"^project\s*(\d+)", name, flags=re.IGNORECASE)
            if not m:
                m = re.match(r"^project(\d+)", name, flags=re.IGNORECASE)
            if m:
                try:
                    return (int(m.group(1)), name.lower())
                except ValueError:
                    pass
            return (10**9, name.lower())
        stages: List[int] = []
        summaries: List[Tuple[Path, int, int]] = []
        for p in sorted(projects, key=_sort_key):
            stage, percent = detect_stage(p)
            stages.append(stage)
            summaries.append((p, stage, percent))

        # Update summary text
        total = max(1, len(summaries))
        done = sum(1 for _, s, _ in summaries if s == ProjectStage.RENDER)
        # Progress definition:
        # - Gray/Story: 0/3 (0%)
        # - TTS (yellow): 2/3 (~66%)
        # - Render (green): 3/3 (100%)
        # We already map Story -> 0, TTS -> 66, Render -> 100
        avg_percent = int(sum(percent for _, _, percent in summaries) / total)
        self._summary.setText(f"Всего: {len(summaries)} | Готово: {done} | Прогресс: {avg_percent}%")
        # Animate progress bar towards avg_percent
        if self._progress_anim is not None and self._progress_anim.state() == QtCore.QAbstractAnimation.Running:
            self._progress_anim.stop()
        self._progress_anim = QtCore.QPropertyAnimation(self._progress, b"value")
        self._progress_anim.setDuration(400)
        self._progress_anim.setStartValue(self._progress.value())
        self._progress_anim.setEndValue(avg_percent)
        self._progress_anim.setEasingCurve(QtCore.QEasingCurve.Type.InOutCubic)
        self._progress_anim.start()

        # Rebuild dot grid when count changes and adapt grid columns
        desired = len(summaries)
        current = len(self._dots)
        if current != desired:
            while self._grid.count():
                item = self._grid.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.setParent(None)
            self._dots = [DotWidget(self._dot_size, self) for _ in range(desired)]

        # Lay out left-to-right with up to 10 dots per row
        self._cols_hint = max(1, min(10, desired))
        self._apply_grid_columns(self._cols_hint)

        # Apply colors and tooltips
        for dot, (p, stage, percent) in zip(self._dots, summaries):
            dot.setStageColor(STAGE_TO_COLOR[stage])
            stage_text = {
                ProjectStage.NOT_STARTED: "не начат",
                ProjectStage.STORY: "сценарий",
                ProjectStage.TTS: "озвучка",
                ProjectStage.RENDER: "рендер",
            }[stage]
            dot.setToolTip(f"{p.name}: {stage_text} ({percent}%)\n{p}")
            # Open folder on double click
            dot.mouseDoubleClickEvent = lambda _e, path=p: os.startfile(str(path))

        self.directoryChanged.emit()
        self._install_drag_filter()
        self._adapt_size_to_projects(len(self._dots), self._cols_hint)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        # Keep grid consistent with current hint when resized programmatically
        if self._dots:
            self._apply_grid_columns(self._cols_hint)

    # --- Grid/Size helpers ---
    def _suggest_cols(self, total: int) -> int:
        # Keep compatibility if used elsewhere; cap at 10 per row
        return max(1, min(10, total))

    def _apply_grid_columns(self, cols: int) -> None:
        if cols <= 0:
            cols = 6
        # Clear and re-add respecting column count
        while self._grid.count():
            item = self._grid.takeAt(0)
            if (w := item.widget()) is not None:
                # do not delete dots, they remain in self._dots
                pass
        n = len(self._dots)
        if n == 0:
            return
        rows = (n + cols - 1) // cols
        for i, dot in enumerate(self._dots):
            r = i // cols
            # count of items in this row
            start_idx = r * cols
            end_idx = min(start_idx + cols, n)
            row_count = max(0, end_idx - start_idx)
            # center this row segment within [0..cols-1]
            start_col = (cols - row_count) // 2
            c = start_col + (i - start_idx)
            self._grid.addWidget(dot, r, c)

    def _adapt_size_to_projects(self, count: int, cols: int) -> None:
        if count <= 0:
            self.resize(max(self.width(), 420), max(self.height(), 220))
            return
        rows = (count + cols - 1) // cols
        hspace = self._grid.horizontalSpacing() or 10
        vspace = self._grid.verticalSpacing() or 10
        grid_w = cols * self._dot_size + (cols - 1) * hspace
        grid_h = rows * self._dot_size + (rows - 1) * vspace
        # paddings: root(10*2) + panel(16*2) + some breathing
        side_padding = 10 * 2 + 16 * 2
        vertical_padding = 10 * 2 + 14 * 2
        header_h = 56
        progress_h = 40
        target_w = max(420, grid_w + side_padding + 40)
        target_h = max(220, header_h + grid_h + progress_h + vertical_padding)
        self.resize(target_w, target_h)
        # Adaptive window height: rows * (dot+spacing) + header/padding, bounded
        rows = (len(self._dots) + max(cols,1) - 1) // max(cols,1)
        panel_padding = 14 + 14
        header_h = 48
        progress_h = 36
        grid_h = rows * (self._dot_size + 14) + 10
        target_h = max(220, header_h + grid_h + progress_h + panel_padding + 40)
        self.resize(max(self.width(), 420), target_h)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        # Hide instead of closing; keep tray app running
        event.ignore()
        self.hide()

    # --- Drag anywhere support (frameless window) ---
    def _install_drag_filter(self) -> None:
        # Install on self and all current children
        self.installEventFilter(self)
        for obj in self.findChildren(QtCore.QObject):
            obj.installEventFilter(self)

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() == QtCore.QEvent.Type.MouseButtonPress:
            mouse = QtGui.QMouseEvent(event)
            if mouse.button() == QtCore.Qt.MouseButton.LeftButton:
                self._dragging = True
                self._drag_offset = mouse.globalPosition().toPoint() - self.frameGeometry().topLeft()
        elif event.type() == QtCore.QEvent.Type.MouseMove:
            if self._dragging:
                mouse = QtGui.QMouseEvent(event)
                if mouse.buttons() & QtCore.Qt.MouseButton.LeftButton:
                    self.move(mouse.globalPosition().toPoint() - self._drag_offset)
                    return True
        elif event.type() == QtCore.QEvent.Type.MouseButtonRelease:
            self._dragging = False
        return super().eventFilter(obj, event)


class TrayController(QtCore.QObject):
    def __init__(self, window: DashboardWindow, parent: QtCore.QObject | None = None):
        super().__init__(parent)
        self.window = window
        self.tray = QtWidgets.QSystemTrayIcon(self)
        icon = QtWidgets.QApplication.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_ComputerIcon)
        self.tray.setIcon(icon)
        self.tray.setToolTip("YouTubeStory Monitor")

        menu = QtWidgets.QMenu()
        act_show = menu.addAction("Показать / Скрыть")
        act_refresh = menu.addAction("Обновить")
        menu.addSeparator()
        act_quit = menu.addAction("Выход")
        self.tray.setContextMenu(menu)

        act_show.triggered.connect(self.toggle_window)
        act_refresh.triggered.connect(self.window.reload)
        act_quit.triggered.connect(QtWidgets.QApplication.instance().quit)

        self.tray.activated.connect(self._on_activated)
        self.tray.show()

    @QtCore.Slot(QtWidgets.QSystemTrayIcon.ActivationReason)
    def _on_activated(self, reason: QtWidgets.QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QtWidgets.QSystemTrayIcon.ActivationReason.Trigger,
            QtWidgets.QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.toggle_window()

    @QtCore.Slot()
    def toggle_window(self) -> None:
        if self.window.isVisible():
            self.window.hide()
        else:
            # Position near tray if possible
            screen = QtGui.QGuiApplication.primaryScreen()
            if screen is not None:
                geo = screen.availableGeometry()
                w = self.window.frameGeometry()
                self.window.move(geo.right() - w.width() - 24, geo.bottom() - w.height() - 24)
            self.window.show()
            self.window.raise_()
            self.window.activateWindow()


# -----------------------------
# App bootstrap
# -----------------------------
def apply_dark_palette(app: QtWidgets.QApplication) -> None:
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(24, 24, 27))
    palette.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(229, 231, 235))
    palette.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(17, 17, 20))
    palette.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(30, 30, 34))
    palette.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor(24, 24, 27))
    palette.setColor(QtGui.QPalette.ColorRole.ToolTipText, QtGui.QColor(229, 231, 235))
    palette.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor(229, 231, 235))
    palette.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(31, 31, 36))
    palette.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(229, 231, 235))
    palette.setColor(QtGui.QPalette.ColorRole.BrightText, QtCore.Qt.GlobalColor.red)
    palette.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor("#22c55e"))
    palette.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor(0, 0, 0))
    app.setPalette(palette)


def apply_impact_font(app: QtWidgets.QApplication) -> None:
    """Load Impact font from assets and apply globally if available."""
    root = Path(__file__).resolve().parent.parent
    impact_path = root / "assets" / "fonts" / "Impact.ttf"
    if impact_path.exists():
        fid = QtGui.QFontDatabase.addApplicationFont(str(impact_path))
        families = QtGui.QFontDatabase.applicationFontFamilies(fid)
        if families:
            font = QtGui.QFont(families[0], 10)
            app.setFont(font)


def find_final_dir() -> Path:
    # script: YouTubeStory/scripts/tray_monitor.py → base: parent.parent
    here = Path(__file__).resolve()
    root = here.parent.parent
    final_dir = root / "final"
    return final_dir


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    apply_dark_palette(app)
    apply_impact_font(app)

    final_dir = find_final_dir()
    final_dir.mkdir(parents=True, exist_ok=True)

    window = DashboardWindow(final_dir)
    window.hide()  # start minimized to tray
    _tray = TrayController(window)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())


