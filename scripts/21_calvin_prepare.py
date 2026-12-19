"""Prepare the official CALVIN debug dataset (Mees et al., RA-L 2022) as a second, fixed-view benchmark.

Source: http://calvin.cs.uni-freiburg.de/dataset/calvin_debug_dataset.zip
(sha256 c66d09147e2c806b244f18ea7d61e388d4dac11f828929779437f728d03e1204), unpacked to
data/calvin/raw/calvin_debug_dataset. It holds two continuous play recordings in environment D:
"training" (frames 358482-361252) and "validation" (frames 553567-555241).

For every frame we keep the static camera (200x200 RGB, resized to 128x128 bilinear as for Kitchen),
scene_obs (24-D object state) and the gripper action. Output: data/calvin/<split>.npz
"""
import numpy as np
from PIL import Image

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import DATA

RAW = DATA / "calvin" / "raw" / "calvin_debug_dataset"


def main():
    for split in ("training", "validation"):
        s, e = np.load(RAW / split / "ep_start_end_ids.npy")[0]
        frames, scene, robot, grip = [], [], [], []
        for i in range(int(s), int(e) + 1):
            d = np.load(RAW / split / f"episode_{i:07d}.npz", allow_pickle=False)
            frames.append(np.asarray(Image.fromarray(d["rgb_static"]).resize((128, 128), Image.Resampling.BILINEAR)))
            scene.append(d["scene_obs"])
            robot.append(d["robot_obs"])
            grip.append(d["actions"][-1])
        np.savez_compressed(DATA / "calvin" / f"{split}.npz", frames=np.stack(frames), scene_obs=np.stack(scene),
                            robot_obs=np.stack(robot), gripper_action=np.array(grip), first_id=int(s))
        print(split, len(frames), flush=True)


if __name__ == "__main__":
    main()
