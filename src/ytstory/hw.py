import json
import os
import platform
import subprocess
from dataclasses import dataclass, asdict


@dataclass
class GpuInfo:
    name: str | None
    memory_mb: int | None
    driver: str | None
    cuda_available: bool


@dataclass
class HwProfile:
    os: str
    cpu_logical_cores: int
    ram_gb: float | None
    gpu: GpuInfo


def _try_run(cmd: list[str]) -> tuple[int, str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        return 0, out
    except Exception as e:
        try:
            return getattr(e, "returncode", 1), getattr(e, "output", "")
        except Exception:
            return 1, ""


def detect_profile() -> HwProfile:
    # CPU / RAM
    cpu_logical = os.cpu_count() or 1
    ram_gb = None
    try:
        import psutil  # type: ignore

        ram_gb = (psutil.virtual_memory().total or 0) / (1024 ** 3)
    except Exception:
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram_gb = float(stat.ullTotalPhys) / (1024 ** 3)
        except Exception:
            ram_gb = None

    # GPU
    rc, out = _try_run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if rc == 0 and out.strip():
        try:
            line = out.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            name = parts[0]
            mem_mb = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
            driver = parts[2] if len(parts) > 2 else None
            gpu = GpuInfo(name=name, memory_mb=mem_mb, driver=driver, cuda_available=True)
        except Exception:
            gpu = GpuInfo(name=None, memory_mb=None, driver=None, cuda_available=True)
    else:
        gpu = GpuInfo(name=None, memory_mb=None, driver=None, cuda_available=False)

    return HwProfile(
        os=platform.platform(),
        cpu_logical_cores=cpu_logical,
        ram_gb=ram_gb,
        gpu=gpu,
    )


def save_profile(profile: HwProfile, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(profile), f, ensure_ascii=False, indent=2)


def load_profile(path: str) -> HwProfile | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        gpu = data.get("gpu", {})
        return HwProfile(
            os=data.get("os", ""),
            cpu_logical_cores=int(data.get("cpu_logical_cores", 1)),
            ram_gb=float(data.get("ram_gb")) if data.get("ram_gb") is not None else None,
            gpu=GpuInfo(
                name=gpu.get("name"),
                memory_mb=int(gpu.get("memory_mb")) if gpu.get("memory_mb") is not None else None,
                driver=gpu.get("driver"),
                cuda_available=bool(gpu.get("cuda_available", False)),
            ),
        )
    except Exception:
        return None


def recommend_settings(profile: HwProfile) -> dict[str, str]:
    # LLM/Ollama
    threads = str(max(1, profile.cpu_logical_cores))
    # Batch зависит от памяти GPU (если есть)
    mem_mb = profile.gpu.memory_mb or 0
    if mem_mb >= 16384:
        batch = "1536"
    elif mem_mb >= 12288:
        batch = "1024"
    elif mem_mb >= 8192:
        batch = "768"
    else:
        batch = "512"

    parallel = str(max(2, min(8, (profile.cpu_logical_cores // 2) or 2)))

    # NVENC preset / cq — больше нагрузка GPU при p3 и cq≈21
    nvenc_preset = os.getenv("NVENC_PRESET", "p3")
    nvenc_cq = os.getenv("NVENC_CQ", "21")

    return {
        "LLM_NUM_THREAD": threads,
        "LLM_NUM_BATCH": batch,
        "LLM_NUM_GPU": "1" if profile.gpu.cuda_available else "0",
        "OLLAMA_NUM_PARALLEL": parallel,
        "NVENC_PRESET": nvenc_preset,
        "NVENC_CQ": nvenc_cq,
    }


