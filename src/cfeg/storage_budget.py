"""Optional total-artifact and shared-filesystem free-space guard."""
import os
from pathlib import Path
import shutil


def guard_new_storage():
    target=os.environ.get('CFEG_NEW_STORAGE_ROOT')
    if not target:return
    root=Path(target)
    maximum=float(os.environ.get('CFEG_NEW_STORAGE_MAX_GB','200'))*1e9
    minimum=float(os.environ.get('CFEG_NEW_STORAGE_MIN_FREE_GB','100'))*1e9
    used=0
    for path in root.rglob('*'):
        try:
            if path.is_file() and not path.is_symlink():used+=path.stat().st_size
        except FileNotFoundError:
            # Atomic progress/download publication can remove a .tmp/.part entry.
            continue
    free=shutil.disk_usage(root).free
    if used>maximum or free<minimum:
        raise RuntimeError(f'Artifact storage budget exceeded: used={used/1e9:.2f}GB free={free/1e9:.2f}GB')
