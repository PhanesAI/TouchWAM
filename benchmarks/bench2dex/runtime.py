"""Shared Bench2Dex evaluation process and result utilities."""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Sharpa tasks 26/32/73, evaluated together by one multi-task model.
TASKS = ("26_canned_food_tray_line_arrangement", "32_baking_tray_prep_with_tools", "73_jigsaw_puzzle_assembly")
# Every task of the Bench2Dex release catalog (scenes/task.md); each has replay demonstrations.
ALL_TASKS = (
    "03_wine_glass_plate_balance", "06_fruit_bowl_loading", "07_citrus_plate_loading", "08_frypan_stand_pour",
    "09_cleaner_moisturizer_box_loading", "12_screwdriver_box_and_hammer", "21_condiment_box_loading",
    "22_tool_box_loading", "24_stationery_category_sorting", "26_canned_food_tray_line_arrangement",
    "27_ball_box_loading", "32_baking_tray_prep_with_tools", "34_fridge_wine_interhand_pour", "42_trash_disposal",
    "43_fridge_fruit_shelf_sorting", "44_microwave_bowl_loading", "51_toilet_lid_cleaner_pour",
    "60_breadbasket_fast_food_loading", "61_medicine_shoebox_pack", "62_shoebox_accessory_pack",
    "64_sports_ball_cup_sort", "67_faucet_cup_water_fill", "73_jigsaw_puzzle_assembly", "76_soup_serving",
    "79_bimanual_piano_melody", "80_gaming_desk_setup",
)
TOUCHWAM_VERSION = "touchwam_regions_v1"


def export_tasks(meta):
    """Tasks of one evaluation export, in catalog order; an export may hold one task or several."""
    prompts = meta.get("task_prompts", {})
    tasks = tuple(task for task in ALL_TASKS if task in prompts)
    if not tasks or len(tasks) != len(prompts):
        raise ValueError(f"Export prompts name unknown Bench2Dex tasks: {sorted(prompts)}")
    # Without an embodiment record the adapter assumes Sharpa, so only its tasks are valid.
    if "embodiment" not in meta and not set(tasks) <= set(TASKS):
        raise ValueError(f"Export without an embodiment record can only hold Sharpa tasks, got {tasks}")
    return tasks


def tactile_sensors(metadata):
    """Tactile sites the export reads: 10 fingertips for Sharpa exports (no list recorded), 8 to 10 for others."""
    return len(metadata.get("tactile_sites") or []) or 10


def tactile_gap(touch, steps, sensors=10, history=4):
    """Why an episode's live tactile record is incomplete, or None when it is complete.

    Every 20 Hz step is either sampled or deliberately skipped. Without skips the history is
    full from the fourth step on. With chunk-boundary sampling only the frames a request sends
    are sampled, and every request after the episode's first must carry a full history.
    """
    if not touch.get("enabled"):
        return "tactile input is disabled"
    observed, skipped = touch.get("observation_frames", 0), touch.get("skipped_frames", 0)
    if observed + skipped != steps:
        return f"{observed} sampled + {skipped} skipped frames for {steps} policy steps"
    if touch.get("valid_sensor_frames") != sensors * observed:
        return "some sensors were missing from sampled frames"
    if not skipped:
        if touch.get("full_history_frames") != max(0, steps - (history - 1)):
            return "history was not continuous"
    elif touch.get("requests_with_full_history") != max(0, touch.get("requests", 0) - 1):
        return "a model request was sent without a full tactile history"
    return None


def entry_command(*args):
    """Run this package's CLI with the interpreter that holds the model dependencies."""
    return [sys.executable, str(ROOT / "benchmarks/bench2dex/__main__.py"), *args]

def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def run_child(command, env, log_path, timeout):
    with log_path.open("w") as log:
        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return child.wait(timeout=timeout)
        except BaseException:
            # Only the simulator we just launched; never touch the external model server.
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise
