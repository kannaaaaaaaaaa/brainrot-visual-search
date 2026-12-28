from pathlib import Path
import argparse
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent

def run(script, args, log):
    command = [sys.executable, str(ROOT/script), *map(str,args)]
    print(f"Running {script}... ", flush=True)
    with log.open("w",encoding="utf-8") as fh:
        subprocess.run(command, stdout=fh, stderr=subprocess.STDOUT, check=True)
    print(f"Completed; see {log}",flush=True)

def verify(eye_data, overlay_data):
    """Compare every numeric and categorical aggregate with the original pilot."""
    expected = {
        "group_summary.csv":eye_data,
        "paired_stage_route_summary.csv":overlay_data,
        "maze_group_summary.csv":overlay_data,
        "maze_answer_key.csv":overlay_data,
    }
    for filename, actual_dir in expected.items():
        ref = pd.read_csv(ROOT/"reference"/filename)
        actual = pd.read_csv(actual_dir/filename)
        pd.testing.assert_frame_equal(ref, actual, check_exact=False,
                                     atol=1e-8, rtol=1e-8, check_dtype=False)
        print(f"PASS: {filename} ({len(actual)} rows)")
    trial = pd.read_csv(eye_data/"trial_metrics.csv")
    assert len(trial)==42 and trial.participant_id.nunique()==7
    assert trial.gaze_quality_pass.sum()==39
    assert trial.accuracy.isna().all() and trial.rt_s.isna().all()
    print("PASS: 7 people, 42 trials, 39 gaze-quality passes; response accuracy and exact RT absent.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir",type=Path,default=ROOT/"raw_exports")
    p.add_argument("--image-dir",type=Path,default=ROOT/"maze_images")
    p.add_argument("--output-dir",type=Path,default=ROOT/"results")
    a = p.parse_args()
    raw, images, out = [x.resolve() for x in (a.raw_dir,a.image_dir,a.output_dir)]
    missing = [raw/f"all_{kind}.xls" for kind in ("messages","fixations","samples")
               if not (raw/f"all_{kind}.xls").is_file()]
    if missing:
        p.error("Missing input files: " + ", ".join(map(str,missing)) +
                ". Copy the original exports into raw_exports or use --raw-dir.")
    for s in range(1,4):
        for phase in range(1,3):
            if not (images/f"maze_s{s}_{phase:02d}.webp").is_file():
                p.error(f"Missing maze image: maze_s{s}_{phase:02d}.webp in {images}")
    out.mkdir(parents=True,exist_ok=True)
    eye, overlays, slides = (out/"eye_tracking",out/"maze_overlays",out/"presentation")
    run("analyze.py",["--input-dir",raw,"--output-dir",eye],out/"01_eye_tracking.log")
    run("analyze_overlays.py",["--image-dir",images,"--data-dir",eye/"data",
                               "--output-dir",overlays],out/"02_maze_overlays.log")
    verify(eye/"data",overlays/"data")
    run("presentation_results.py",["--eye-data",eye/"data","--spatial-data",overlays/"data",
                                    "--output-dir",slides],out/"03_presentation.log")
    print("All slide statistics reproduced. Open",slides/"presentation_findings.md")
    print("Exact source overlay:",overlays/"figures"/"maze_05_heatmaps_scanpaths.png")

if __name__ == "__main__":
    main()
