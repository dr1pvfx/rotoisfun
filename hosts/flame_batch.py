from pathlib import Path
import flame


def build_batch():
    script = Path(__file__).resolve()
    setup = script.with_suffix(".batch")
    if setup.exists() or setup.is_symlink():
        raise FileExistsError(setup)

    directory = script.parent / FOLDER
    paths = []
    for name in NAMES:
        for i in range(1, COUNT + 1):
            frame = directory / f"{name}.{i:06}.exr"
            if not frame.is_file() or frame.stat().st_size == 0:
                raise FileNotFoundError(frame)
        suffix = f"[000001-{COUNT:06}]" if COUNT > 1 else "000001"
        paths.append(str(directory / f"{name}.{suffix}.exr"))

    group = "Roto_" + FOLDER[-6:]
    desktop = flame.projects.current_project.current_workspace.desktop
    if any(b.name.get_value() == group for b in desktop.batch_groups):
        raise RuntimeError(f"Batch group already exists: {group}")
    flame.batch.create_batch_group(
        group, reels=["Mattes"], start_frame=FIRST, duration=COUNT
    )
    if flame.batch.name.get_value() != group:
        raise RuntimeError("New Batch group did not become active")
    for path in paths:
        if not flame.batch.import_clip(path, "Mattes"):
            raise RuntimeError(f"Import failed: {path}")
    flame.batch.organize()
    if not flame.batch.save_setup(str(setup)):
        raise RuntimeError(f"Could not save {setup}")
    print(f"Saved {setup}. Keep {directory} online.")


build_batch()
