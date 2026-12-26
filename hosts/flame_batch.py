from pathlib import Path
import flame


def build_batch():
    script = Path(__file__).resolve()
    setup = script.with_suffix(".batch")
    if setup.exists() or setup.is_symlink():
        raise FileExistsError(setup)

    directory = script.parent / FOLDER
    masks = []
    for stem in MASKS:
        path = directory / f"{stem}.mask"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as stream:
            if stream.readline(64).strip() != b"Module Mask":
                raise ValueError(f"Invalid GMask Tracer setup: {path}")
        masks.append(path)
    if masks:
        tracer_type = next(
            (name for name in flame.batch.node_types
             if name.replace(" ", "").casefold() == "gmasktracer"),
            None,
        )
        if not tracer_type:
            raise RuntimeError("GMask Tracer is unavailable in this Flame installation")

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
    # The editable branches are independent of their rendered references.
    # Flame 2026.1 and later can generate a matte without a Front connection.
    for path in masks:
        tracer = flame.batch.create_node(tracer_type)
        if not tracer or not tracer.load_node_setup(str(path)):
            raise RuntimeError(
                f"Could not load GMask Tracer setup {path}. "
                f"Reference clips remain in {group}. Batch was not saved."
            )
        tracer.name = f"RIF_{path.stem}"
    flame.batch.organize()
    if setup.exists() or setup.is_symlink():
        raise FileExistsError(setup)
    if not flame.batch.save_setup(str(setup)):
        raise RuntimeError(f"Could not save {setup}")
    print(f"Saved {setup}. Keep {directory} online.")


build_batch()
