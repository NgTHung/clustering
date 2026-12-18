"""Record verified experiment tables locally for W&B sync."""

import os
from pathlib import Path


def log_run(root, name, config, frames, images=None):
    """Save the named run's configuration, data frames and optional images.

    The offline run directory is printed after W&B finishes writing it.
    Missing values in the data frames are stored as JSON null.
    """
    import wandb

    project = os.environ.get("WANDB_PROJECT") or "clustering-reproduction"
    with wandb.init(project=project, mode="offline", dir=str(root.resolve()),
                    name=name, config=config, save_code=False) as run:
        payload = {
            key: wandb.Table(dataframe=frame.astype(object).where(frame.notna(), None))
            for key, frame in frames.items()
        }
        for key, path in (images or {}).items():
            payload[key] = wandb.Image(str(path))
        run.log(payload)
        directory = Path(run.dir).parent
    print(f"{name}: {directory}", flush=True)
