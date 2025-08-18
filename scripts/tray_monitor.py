from __future__ import annotations

import os
import sys
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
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
# Domain: Variants per project
# -----------------------------
def _read_channels_list(project_root: Path) -> List[str]:
    ch_file = project_root / "channels" / "channels.txt"
    names: List[str] = []
    try:
        with ch_file.open("r", encoding="utf-8") as f:
            for raw in f:
                name = raw.strip()
                if name:
                    names.append(name)
    except Exception:
        pass
    # de-duplicate preserving order
    seen: set[str] = set()
    uniq: List[str] = []
    for n in names:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return uniq


def _project_root_from_final(final_dir: Path) -> Path:
    # final_dir = <root>/final
    return final_dir.parent


def scan_variants(project_dir: Path) -> Tuple[List[Path], List[Tuple[Path, str]]]:
    """Return (variant_dirs_all, rendered_variants_with_channel)

    - variant_dirs_all: every subdir matching vNN
    - rendered_variants_with_channel: list of (vdir, channel) for those that have video.mp4
    """
    vdirs: List[Path] = []
    rendered: List[Tuple[Path, str]] = []
    try:
        for name in sorted(os.listdir(project_dir)):
            if not name.lower().startswith("v"):
                continue
            vpath = project_dir / name
            if not vpath.is_dir():
                continue
            vdirs.append(vpath)
            has_video = (vpath / "video.mp4").exists()
            ch = ""
            try:
                info = parse_info_file(vpath / "info.txt")
                ch = (info.get("channel") or "").strip()
            except Exception:
                ch = ""
            if has_video:
                rendered.append((vpath, ch))
    except Exception:
        pass
    return vdirs, rendered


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
    openDetail = QtCore.Signal(object)
    openProjects = QtCore.Signal()

    def __init__(self, final_dir: Path, parent: QtWidgets.QWidget | None = None, mode: str = "projects", detail_project: Optional[Path] = None):
        super().__init__(parent)
        self._final_dir = final_dir
        self._dot_size = 16
        # Panels per project
        self._panels: Dict[str, 'ProjectPanel'] = {}
        self._watcher = QtCore.QFileSystemWatcher(self)
        self._project_info_paths: List[str] = []
        self._dragging = False
        self._drag_offset = QtCore.QPoint(0, 0)
        self._cols_hint = 10

        # Window chrome (custom frameless fixed-size like раньше)
        self.setWindowTitle("YouTubeStory Monitor")
        self.setWindowFlag(QtCore.Qt.WindowType.FramelessWindowHint, True)
        self.setWindowFlag(QtCore.Qt.WindowType.Tool, True)
        self.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint, False)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        # Fixed window width; height will adapt to content
        self._fixed_width = 760
        self.setFixedWidth(self._fixed_width)
        self.setMinimumHeight(420)

        # Header
        self._btn_back = QtWidgets.QToolButton()
        self._btn_back.setText("←")
        self._btn_back.setFixedWidth(28)
        self._btn_back.setStyleSheet(
            "QToolButton { color:#e5e7eb; background: rgba(255,255,255,0.04);"
            " border:1px solid #3b414b; border-radius:10px; padding:2px 6px; }"
            "QToolButton:hover { background: rgba(255,255,255,0.08);}"
        )
        self._btn_back.clicked.connect(self.openProjects.emit)
        self._btn_back.setVisible(False)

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

        # Custom draggable top bar (no native titlebar)
        header = QtWidgets.QHBoxLayout()
        header.addWidget(self._btn_back)
        header.addWidget(self._title)
        header.addStretch(1)
        header.addWidget(self._summary)
        header.addSpacing(8)
        header.addWidget(self._btn_hide)
        header.addWidget(self._btn_close)

        # Content stack: projects grid / project detail grid
        self._proj_grid = QtWidgets.QGridLayout()
        self._proj_grid.setHorizontalSpacing(14)
        self._proj_grid.setVerticalSpacing(8)
        self._proj_page = QtWidgets.QWidget()
        self._proj_page.setLayout(self._proj_grid)

        self._detail_grid = QtWidgets.QGridLayout()
        self._detail_grid.setHorizontalSpacing(10)
        self._detail_grid.setVerticalSpacing(8)
        self._detail_page = QtWidgets.QWidget()
        self._detail_page.setLayout(self._detail_grid)
        # Stacked pages are placed inside a scroll area to avoid cut-offs
        self._stack = QtWidgets.QStackedLayout()
        self._stack_container = QtWidgets.QWidget()
        self._stack_container.setLayout(self._stack)
        self._stack.addWidget(self._proj_page)    # index 0
        self._stack.addWidget(self._detail_page)  # index 1
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidget(self._stack_container)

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
        # Ensure QSS background repaints fully on translucent windows
        self._panel.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        self._panel.setAutoFillBackground(True)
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
        inner.addWidget(self._scroll, 1)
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
            "QToolTip { background-color: rgba(30,32,36,0.98);"
            "  color: #e5e7eb; border:1px solid #3b414b; border-radius:6px; padding:4px 8px; }"
        )

        # Enable drag anywhere inside header/panel (frameless)

        # Watch changes
        self._watcher.directoryChanged.connect(self._on_dir_changed)
        self._watcher.fileChanged.connect(self._on_file_changed)

        # State for tiles and view mode
        self._tiles: Dict[str, 'ProjectTile'] = {}
        self._mode: str = (mode or "projects")
        self._detail_projm: Optional[Path] = detail_project

        self.reload()
        self._start_watching()
        self._install_drag_filter()

        # Shortcuts: Esc → back, Ctrl+R → reload
        self._sc_esc = QtGui.QShortcut(QtGui.QKeySequence("Esc"), self)
        self._sc_esc.activated.connect(self.navigate_to_projects)
        self._sc_reload = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+R"), self)
        self._sc_reload.activated.connect(self.reload)

    # --- Watching ---
    def _start_watching(self) -> None:
        # Reset watched targets
        dirs = self._watcher.directories()
        files = self._watcher.files()
        if dirs:
            self._watcher.removePaths(dirs)
        if files:
            self._watcher.removePaths(files)
        if self._final_dir.exists():
            self._watcher.addPath(str(self._final_dir))
        info_paths: List[str] = []
        file_paths: List[str] = []
        for p in sorted(self._final_dir.iterdir() if self._final_dir.exists() else []):
            if not p.is_dir():
                continue
            # watch project directory itself for new variants/files
            self._watcher.addPath(str(p))
            info_file = p / "info.txt"
            if info_file.exists():
                info_paths.append(str(info_file))
            # watch root story.wav (signals TTS readiness)
            wav_file = p / "story.wav"
            if wav_file.exists():
                file_paths.append(str(wav_file))
            # watch variant info/video
            try:
                for name in os.listdir(p):
                    if not name.lower().startswith("v"):
                        continue
                    vdir = p / name
                    if not vdir.is_dir():
                        continue
                    # also watch variant directory
                    self._watcher.addPath(str(vdir))
                    vinfo = vdir / "info.txt"
                    if vinfo.exists():
                        info_paths.append(str(vinfo))
                    vmp4 = vdir / "video.mp4"
                    if vmp4.exists():
                        file_paths.append(str(vmp4))
            except Exception:
                pass
        if info_paths:
            self._watcher.addPaths(info_paths)
        if file_paths:
            self._watcher.addPaths(file_paths)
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
        # Compute channels list once
        root = _project_root_from_final(self._final_dir)
        channel_names = _read_channels_list(root)
        total_videos = 0
        done_videos = 0

        # Remove tiles for deleted projects
        keep_keys = {str(p) for p in sorted(projects, key=_sort_key)}
        for key in list(self._tiles.keys()):
            if key not in keep_keys:
                tile = self._tiles.pop(key)
                tile.setParent(None)

        # Build/update tiles
        tiles: List['ProjectTile'] = []
        for p in sorted(projects, key=_sort_key):
            tile = self._tiles.get(str(p))
            if tile is None:
                tile = ProjectTile(p, channel_names, self)
                tile.clicked.connect(self._on_tile_clicked)
                self._tiles[str(p)] = tile
            tile.refresh()
            tiles.append(tile)
            total_videos += max(1, tile.total_target())
            done_videos += tile.done_count()

        if self._mode == "projects":
            # Relayout grid
            while self._proj_grid.count():
                item = self._proj_grid.takeAt(0)
                if (w := item.widget()) is not None:
                    pass
            # Projects page: max 5 per row, stretched to fit width without overflow
            cols = min(5, max(1, len(tiles)))
            for i, tile in enumerate(tiles):
                r = i // cols
                c = i % cols
                if i < cols:
                    self._proj_grid.setColumnStretch(i, 1)
                self._proj_grid.addWidget(tile, r, c)
            # Summary (all projects)
            avg_percent = int(100 * (done_videos / max(1, total_videos)))
            self._summary.setText(f"Видео: {done_videos}/{total_videos} | Прогресс: {avg_percent}%")
            self._animate_progress(avg_percent)
            self._stack.setCurrentIndex(0)
            self._btn_back.setVisible(False)
            self._title.setText("Проекты")
            # Height only adapts; width fixed
            self._auto_resize_to_grid(item_count=len(tiles), cols=cols, tile_w=int(self._fixed_width / max(1, cols)) - 40, tile_h=118)
        else:
            # In detail mode, keep the same selected project grid updated
            if self._detail_projm is not None:
                self._refresh_detail_grid(self._detail_projm)
            self._stack.setCurrentIndex(1)
            self._btn_back.setVisible(True)
            if self._detail_projm is not None:
                self._title.setText(self._detail_projm.name)
        self.directoryChanged.emit()
        self._install_drag_filter()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        # Reflow on resize
        QtCore.QTimer.singleShot(0, self.reload)

    # --- Grid/Size helpers ---
    def _suggest_cols(self, total: int) -> int:
        # Keep compatibility if used elsewhere; cap at 10 per row
        return max(1, min(10, total))

    def _apply_grid_columns(self, cols: int) -> None:
        # Legacy hook kept for compatibility; not used in grid mode
        return

    def _adapt_size_to_projects(self, count: int, cols: int) -> None:
        # No automatic window resize; content adapts to window
        return

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        # Hide instead of closing; keep tray app running
        event.ignore()
        self.hide()

    # --- Drag anywhere support (frameless window) ---
    def _install_drag_filter(self) -> None:
        # Install on self and key children to support dragging the frameless window
        self.installEventFilter(self)
        for obj in [self._panel]:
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

    @QtCore.Slot(object)
    def _on_tile_clicked(self, tile: 'ProjectTile') -> None:
        self.openDetail.emit(tile._project_dir)

    # Public navigation API (stable): switch content inside the same window
    def navigate_to_detail(self, project_dir: Path) -> None:
        self._mode = "detail"
        self._detail_projm = project_dir
        self._btn_back.setVisible(True)
        self._title.setText(project_dir.name)
        self._refresh_detail_grid(project_dir)
        self._stack.setCurrentIndex(1)
        # Ensure we scroll to top and resize after layout is ready
        QtCore.QTimer.singleShot(0, lambda: self._scroll.verticalScrollBar().setValue(0))
        QtCore.QTimer.singleShot(0, lambda: self._auto_resize_to_grid(item_count=self._detail_grid.count(), cols=max(3, min(9, self._detail_grid.columnCount() if hasattr(self._detail_grid, 'columnCount') else 3)), tile_w=240, tile_h=100))
        self._force_relayout()
        self._force_repaint()

    def navigate_to_projects(self) -> None:
        self._mode = "projects"
        self._detail_projm = None
        self._btn_back.setVisible(False)
        self._title.setText("Проекты")
        self._stack.setCurrentIndex(0)
        self.reload()
        QtCore.QTimer.singleShot(0, lambda: self._scroll.verticalScrollBar().setValue(0))
        self._force_relayout()
        self._force_repaint()

    def _animate_progress(self, value: int) -> None:
        if self._progress_anim is not None and self._progress_anim.state() == QtCore.QAbstractAnimation.Running:
            self._progress_anim.stop()
        self._progress_anim = QtCore.QPropertyAnimation(self._progress, b"value")
        self._progress_anim.setDuration(400)
        self._progress_anim.setStartValue(self._progress.value())
        self._progress_anim.setEndValue(value)
        self._progress_anim.setEasingCurve(QtCore.QEasingCurve.Type.InOutCubic)
        self._progress_anim.start()

    # legacy internal view switchers are no longer used

    def _refresh_detail_grid(self, project_dir: Path) -> None:
        # Clear grid
        while self._detail_grid.count():
            item = self._detail_grid.takeAt(0)
            if (w := item.widget()) is not None:
                w.setParent(None)
        # Rebuild entries from existing variant folders only
        _vdirs, rendered = scan_variants(project_dir)
        entries: List[Tuple[str, Optional[Path], bool]] = []
        for vdir in _vdirs:
            info = parse_info_file(Path(vdir) / "info.txt")
            label = info.get("channel") or Path(vdir).name
            is_done = info.get("render", "").startswith("complete") or (Path(vdir) / "video.mp4").exists()
            entries.append((label, vdir, is_done))
        # Video page: max 10 per row, compact spacing and larger dots
        cols = min(10, max(1, len(entries)))
        done = 0
        for i, (label, vdir, is_done) in enumerate(entries):
            if is_done:
                done += 1
            color = STAGE_TO_COLOR[ProjectStage.RENDER] if is_done else (
                STAGE_TO_COLOR[ProjectStage.TTS]
            )
            cell = VideoDotItem(label, color, self._detail_page)
            # make dots bigger for videos
            cell._dot._diameter = 22
            cell._dot.setFixedSize(22 + 6, 22 + 6)
            cell.setFixedSize(56, 62)
            if vdir is not None:
                cell.mouseDoubleClickEvent = lambda _e, p=vdir: os.startfile(str(p))
            else:
                cell.mouseDoubleClickEvent = lambda _e, p=project_dir: os.startfile(str(p))
            r = i // cols
            c = i % cols
            self._detail_grid.addWidget(cell, r, c)
        # compact spacing
        self._detail_grid.setHorizontalSpacing(4)
        self._detail_grid.setVerticalSpacing(4)
        # Update summary for this project
        total = max(1, len(entries))
        avg_percent = int(100 * (done / total))
        self._summary.setText(f"Видео: {done}/{total} | Прогресс: {avg_percent}%")
        self._animate_progress(avg_percent)
        self._auto_resize_to_grid(item_count=len(entries), cols=cols, tile_w=56, tile_h=62)
        self._force_relayout()
        self._force_repaint()

    def _force_relayout(self) -> None:
        try:
            self._scroll.setUpdatesEnabled(False)
            self._stack.invalidate()
            self._stack.activate()
            self._stack_container.adjustSize()
            self._stack_container.updateGeometry()
            self._scroll.widget().adjustSize()
        except Exception:
            pass
        finally:
            try:
                self._scroll.setUpdatesEnabled(True)
                self._scroll.viewport().update()
            except Exception:
                pass

    def _force_repaint(self) -> None:
        try:
            for w in (self._scroll.viewport(), self._stack_container, self._panel, self):
                w.update()
                w.repaint()
            QtWidgets.QApplication.processEvents()
            QtCore.QTimer.singleShot(0, QtWidgets.QApplication.processEvents)
        except Exception:
            pass

    # --- Auto layout helpers ---
    def _choose_columns(self, item_count: int, *, tile_w: int, margin_w: int, min_cols: int, max_cols: int) -> int:
        # Use fixed window width; do not change window width automatically; cap columns at 10 and item_count
        spacing = 14
        side_padding = 10 * 2 + 16 * 2 + 24  # outer + panel paddings
        available = max(200, self._fixed_width - side_padding - margin_w)
        best = max(min_cols, int((available + spacing) // (tile_w + spacing)))
        best = min(best, max_cols, 10, max(1, item_count))
        return best

    def _auto_resize_to_grid(self, *, item_count: int, cols: int, tile_w: int, tile_h: int) -> None:
        rows = max(1, (item_count + cols - 1) // cols)
        spacing = 14
        content_w = cols * tile_w + (cols - 1) * spacing
        content_h = rows * tile_h + (rows - 1) * spacing
        side_padding = 10 * 2 + 16 * 2 + 24
        header_h = 64
        progress_h = 56
        # Width remains fixed; compute target height only
        total_w = self._fixed_width
        total_h = header_h + content_h + progress_h + 10 * 2 + 14 * 2
        screen = QtGui.QGuiApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            total_h = min(total_h, geo.height() - 40)
            total_h = max(420, total_h)
        try:
            self.setFixedWidth(int(total_w))
            self.setFixedHeight(int(total_h))
        except Exception:
            pass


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

        # Hook navigation signals to perform in-window view switch
        self.window.openDetail.connect(self._open_detail)
        self.window.openProjects.connect(self._open_projects)

    @QtCore.Slot(object)
    def _open_detail(self, project_dir: Path) -> None:
        self.window.navigate_to_detail(project_dir)

    @QtCore.Slot()
    def _open_projects(self) -> None:
        self.window.navigate_to_projects()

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


# ---------------------------------
# UI: Project tile + popover of videos
# ---------------------------------
class ProjectTile(QtWidgets.QFrame):
    clicked = QtCore.Signal(object)  # self

    def __init__(self, project_dir: Path, channel_names: List[str], parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._project_dir = project_dir
        self._channel_names = list(channel_names)
        self._dot = DotWidget(24, self)
        self._label = QtWidgets.QLabel(project_dir.name)
        self._label.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self._meta = QtWidgets.QLabel("")
        self._meta.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignVCenter)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(4)
        lay.addWidget(self._dot, alignment=QtCore.Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(self._label)
        lay.addWidget(self._meta)

        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "QFrame { background: rgba(255,255,255,0.02); border:1px solid #2a2f36; border-radius:10px;}"
            "QFrame:hover { background: rgba(255,255,255,0.05);}"
        )
        # Keep tiles from collapsing visually
        self.setMinimumWidth(120)
        self.setFixedHeight(88)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.clicked.emit(self)
            return
        super().mousePressEvent(event)

    def total_target(self) -> int:
        return max(1, len(self._channel_names))

    def done_count(self) -> int:
        _, rendered = scan_variants(self._project_dir)
        if self._channel_names:
            channels_done = {ch for _, ch in rendered if ch}
            return len([c for c in self._channel_names if c in channels_done])
        return len(rendered)

    def refresh(self) -> None:
        stage, _ = detect_stage(self._project_dir)
        _vdirs, rendered = scan_variants(self._project_dir)
        target = self.total_target()
        done = self.done_count()
        # color
        if done >= target and target > 0:
            color = STAGE_TO_COLOR[ProjectStage.RENDER]
        else:
            if (self._project_dir / "story.wav").exists() or rendered:
                color = STAGE_TO_COLOR[ProjectStage.TTS]
            elif stage == ProjectStage.STORY:
                color = STAGE_TO_COLOR[ProjectStage.STORY]
            else:
                color = STAGE_TO_COLOR[ProjectStage.NOT_STARTED]
        self._dot.setStageColor(color)
        self._dot.setToolTip(f"{self._project_dir.name}: {done}/{target}\n{self._project_dir}")
        self._meta.setText(f"{done}/{target}")


class ProjectPopover(QtWidgets.QFrame):
    def __init__(self, tile: ProjectTile, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._tile = tile
        self.setWindowFlags(QtCore.Qt.WindowType.ToolTip)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet(
            "QFrame { background: rgba(18,20,24,0.98); border:1px solid #2a2f36; border-radius:12px;}"
        )
        self._grid = QtWidgets.QGridLayout(self)
        self._grid.setContentsMargins(10, 10, 10, 10)
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(10)
        self._build()

    def _build(self) -> None:
        # Build dots for variants/channels
        # Determine entries
        _, rendered = scan_variants(self._tile._project_dir)
        channels = self._tile._channel_names
        entries: List[Tuple[str, Path | None, bool]] = []
        if channels:
            produced_map: Dict[str, Path] = {}
            for vdir, ch in rendered:
                if ch and ch not in produced_map:
                    produced_map[ch] = vdir
            for ch in channels:
                vdir = produced_map.get(ch)
                is_done = vdir is not None and (vdir / "video.mp4").exists()
                entries.append((ch, vdir, is_done))
        else:
            for vdir, ch in rendered:
                entries.append((ch or vdir.name, vdir, True))

        # Layout
        cols = max(3, min(10, len(entries)))
        for i, (label, path, is_done) in enumerate(entries):
            w = QtWidgets.QWidget()
            l = QtWidgets.QVBoxLayout(w)
            l.setContentsMargins(4, 2, 4, 2)
            l.setSpacing(2)
            dot = DotWidget(14, w)
            dot.setStageColor(STAGE_TO_COLOR[ProjectStage.RENDER] if is_done else (
                STAGE_TO_COLOR[ProjectStage.TTS] if (self._tile._project_dir / "story.wav").exists() else STAGE_TO_COLOR[ProjectStage.NOT_STARTED]
            ))
            name = QtWidgets.QLabel(label)
            name.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
            name.setStyleSheet("color:#e5e7eb;")
            l.addWidget(dot, alignment=QtCore.Qt.AlignmentFlag.AlignHCenter)
            l.addWidget(name)
            if path is not None:
                dot.mouseDoubleClickEvent = lambda _e, p=path: os.startfile(str(p))
            else:
                dot.mouseDoubleClickEvent = lambda _e, p=self._tile._project_dir: os.startfile(str(p))
            r = i // cols
            c = i % cols
            self._grid.addWidget(w, r, c)

    def show_at_tile(self, tile: ProjectTile) -> None:
        # position popover near tile
        self.adjustSize()
        global_pos = tile.mapToGlobal(tile.rect().bottomRight())
        self.move(global_pos + QtCore.QPoint(8, 8))
        self.show()
class VideoDotItem(QtWidgets.QWidget):
    def __init__(self, label_text: str, color: QtGui.QColor, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._label_text = label_text
        self._dot = DotWidget(14, self)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._dot, alignment=QtCore.Qt.AlignmentFlag.AlignHCenter)

        self.setFixedSize(44, 56)
        self._dot.setStageColor(color)
        # allow hover events
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_Hover, True)

    def setColor(self, color: QtGui.QColor) -> None:
        self._dot.setStageColor(color)

    def enterEvent(self, event: QtGui.QEnterEvent) -> None:  # type: ignore[override]
        # Show tooltip anchored under the dot center
        try:
            center = QtCore.QPoint(self.width() // 2, self._dot.geometry().bottom() + 4)
            global_pos = self.mapToGlobal(center)
            QtWidgets.QToolTip.showText(global_pos, self._label_text, self)
        except Exception:
            pass
        super().enterEvent(event)

    def leaveEvent(self, event: QtGui.QEvent) -> None:  # type: ignore[override]
        try:
            QtWidgets.QToolTip.hideText()
        except Exception:
            pass
        super().leaveEvent(event)
class ProjectPanel(QtWidgets.QWidget):
    def __init__(self, project_dir: Path, channel_names: List[str], parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._project_dir = project_dir
        self._channel_names = list(channel_names)
        self._expanded = False

        self._big = DotWidget(26, self)
        self._name = QtWidgets.QLabel(project_dir.name)
        self._name.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self._meta = QtWidgets.QLabel("")
        self._meta.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self._toggle = QtWidgets.QToolButton()
        self._toggle.setText("▸")
        self._toggle.setCheckable(True)
        self._toggle.setChecked(False)
        self._toggle.setStyleSheet(
            "QToolButton { color:#e5e7eb; background: rgba(255,255,255,0.04);"
            " border:1px solid #3b414b; border-radius:10px; padding:2px 8px; }"
            "QToolButton:hover { background: rgba(255,255,255,0.08);}"
            "QToolButton:checked { background: rgba(34,197,94,0.15);}"
        )
        self._toggle.clicked.connect(self._on_toggle)

        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(4, 0, 4, 0)
        header.setSpacing(8)
        header.addWidget(self._big)
        header.addWidget(self._name, 1)
        header.addWidget(self._meta)
        header.addWidget(self._toggle)

        self._grid = QtWidgets.QGridLayout()
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(10)
        self._grid_widget = QtWidgets.QWidget()
        self._grid_widget.setLayout(self._grid)
        self._grid_widget.setVisible(False)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.addLayout(header)
        layout.addWidget(self._grid_widget)

        # Click header to toggle
        self._big.mousePressEvent = lambda _e: self._toggle.click()
        self._name.mousePressEvent = lambda _e: self._toggle.click()
        self._meta.mousePressEvent = lambda _e: self._toggle.click()

        self._small_dots: List[DotWidget] = []

    def _on_toggle(self) -> None:
        self._expanded = self._toggle.isChecked()
        self._toggle.setText("▾" if self._expanded else "▸")
        self._grid_widget.setVisible(self._expanded)

    def _clear_grid(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
        self._small_dots = []

    def total_target(self) -> int:
        return max(1, len(self._channel_names))

    def done_count(self) -> int:
        _, rendered = scan_variants(self._project_dir)
        # count only those mapped to channels; if no channels, count all existing videos
        if self._channel_names:
            channels_done = {ch for _, ch in rendered if ch}
            return len([c for c in self._channel_names if c in channels_done])
        return len(rendered)

    def refresh(self) -> None:
        # Detect root stage and variants
        stage, _percent = detect_stage(self._project_dir)
        vdirs, rendered = scan_variants(self._project_dir)

        target = self.total_target()
        done = self.done_count()

        # Big dot color: green when all videos done; amber if any progress (wav or some variants); else gray
        if done >= target and target > 0:
            big_color = STAGE_TO_COLOR[ProjectStage.RENDER]
        else:
            # if TTS ready or any variants exist → amber
            if (self._project_dir / "story.wav").exists() or rendered:
                big_color = STAGE_TO_COLOR[ProjectStage.TTS]
            elif stage == ProjectStage.STORY:
                big_color = STAGE_TO_COLOR[ProjectStage.STORY]
            else:
                big_color = STAGE_TO_COLOR[ProjectStage.NOT_STARTED]
        self._big.setStageColor(big_color)
        self._big.setToolTip(f"{self._project_dir.name}: {done}/{target} готово\n{self._project_dir}")

        self._meta.setText(f"{done}/{target}")

        # Build inner dots: existing videos first (green), then remaining placeholders (amber/gray)
        self._clear_grid()
        cols = max(1, min(10, target))
        # Build mapping of produced channels
        produced_ch: List[str] = [ch for (_v, ch) in rendered if ch]
        produced_map: Dict[str, Path] = {}
        for vdir, ch in rendered:
            if ch and ch not in produced_map:
                produced_map[ch] = vdir

        # Create dots for channels
        entries: List[Tuple[str, Path | None, bool]] = []  # (label, path, is_done)
        if self._channel_names:
            for ch in self._channel_names:
                vdir = produced_map.get(ch)
                is_done = vdir is not None and (vdir / "video.mp4").exists()
                entries.append((ch, vdir, is_done))
        else:
            # Fallback: show existing variants only
            for vdir, ch in rendered:
                entries.append((ch or vdir.name, vdir, True))

        # If some remaining slots, add placeholders
        remaining = max(0, target - len([1 for _, _, ok in entries if ok]))
        for _ in range(remaining):
            entries.append(("Осталось", None, False))

        # Lay out
        for i, (label, path, is_done) in enumerate(entries):
            dot = DotWidget(14, self)
            dot.setStageColor(STAGE_TO_COLOR[ProjectStage.RENDER] if is_done else (
                STAGE_TO_COLOR[ProjectStage.TTS] if (self._project_dir / "story.wav").exists() else STAGE_TO_COLOR[ProjectStage.NOT_STARTED]
            ))
            tip_path = str(path) if path else str(self._project_dir)
            tip_status = "готово" if is_done else ("в очереди" if (self._project_dir / "story.wav").exists() else "ожидает")
            dot.setToolTip(f"{self._project_dir.name} · {label}: {tip_status}\n{tip_path}")
            if path is not None:
                dot.mouseDoubleClickEvent = lambda _e, p=path: os.startfile(str(p))
            else:
                dot.mouseDoubleClickEvent = lambda _e, p=self._project_dir: os.startfile(str(p))
            r = i // cols
            c = i % cols
            self._grid.addWidget(dot, r, c)
            self._small_dots.append(dot)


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


