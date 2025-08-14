import time
import json
import os

try:
    import psutil  # type: ignore
except Exception:
    psutil = None


def read_nvidia_smi() -> dict:
    import subprocess
    try:
        out = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,clocks.current.sm",
            "--format=csv,noheader,nounits",
        ], stderr=subprocess.STDOUT, text=True)
        line = out.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_util": float(parts[0]),
            "mem_util": float(parts[1]),
            "mem_used_mb": float(parts[2]),
            "mem_total_mb": float(parts[3]),
            "temp_c": float(parts[4]),
            "sm_clock_mhz": float(parts[5]),
        }
    except Exception:
        return {}


def main() -> int:
    interval = float(os.getenv("HW_MON_INTERVAL", "0.5"))
    duration = float(os.getenv("HW_MON_DURATION", "120"))
    end_time = time.time() + duration
    last = ""
    while time.time() < end_time:
        cpu_pct = psutil.cpu_percent(interval=None) if psutil else None
        ram = psutil.virtual_memory() if psutil else None
        disk = psutil.disk_usage("/") if psutil else None
        gpu = read_nvidia_smi()
        parts = []
        if cpu_pct is not None:
            parts.append(f"CPU {cpu_pct:4.1f}%")
        if ram is not None:
            parts.append(f"RAM {ram.percent:4.1f}% ({ram.used//(1024**3)}/{ram.total//(1024**3)} GB)")
        if disk is not None:
            parts.append(f"Disk {disk.percent:4.1f}%")
        if gpu:
            parts.append(
                f"GPU {gpu.get('gpu_util',0):4.0f}% | VRAM {gpu.get('mem_used_mb',0):.0f}/{gpu.get('mem_total_mb',0):.0f} MB | T {gpu.get('temp_c',0):.0f}C | SM {gpu.get('sm_clock_mhz',0):.0f}MHz"
            )
        line = " | ".join(parts)
        pad = " " * max(0, len(last) - len(line))
        print("\r" + line + pad, end="", flush=True)
        last = line
        time.sleep(interval)
    if last:
        print("\r" + " " * len(last) + "\r", end="", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


