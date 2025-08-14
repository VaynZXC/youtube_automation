import os
from typing import Dict


def _info_path(project_dir: str) -> str:
    return os.path.join(project_dir, "info.txt")


def read_info(project_dir: str) -> Dict[str, str]:
    path = _info_path(project_dir)
    data: Dict[str, str] = {}
    if not os.path.isfile(path):
        return data
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    data[k.strip().lower()] = v.strip()
    except Exception:
        pass
    return data


def write_info(project_dir: str, mapping: Dict[str, str]) -> None:
    path = _info_path(project_dir)
    os.makedirs(project_dir, exist_ok=True)
    current = read_info(project_dir)
    # update
    for k, v in mapping.items():
        current[k.strip().lower()] = v.strip()
    # rebuild lines: preserve original order best-effort
    lines = []
    seen = set()
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if ":" in line:
                        k, _ = line.split(":", 1)
                        key = k.strip().lower()
                        if key in current and key not in seen:
                            lines.append(f"{k.strip()}: {current[key]}\n")
                            seen.add(key)
                        else:
                            lines.append(line)
                    else:
                        lines.append(line)
        except Exception:
            pass
    # append missing keys
    for k, v in current.items():
        if k not in seen:
            lines.append(f"{k}: {v}\n")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(lines)
    os.replace(tmp, path)


def get_stage(project_dir: str, stage: str) -> str:
    stage = stage.strip().lower()
    info = read_info(project_dir)
    return info.get(stage, "pending").lower()


def set_stage(project_dir: str, stage: str, value: str) -> None:
    write_info(project_dir, {stage.strip().lower(): value.strip().lower()})


