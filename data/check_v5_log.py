import os, subprocess
r = subprocess.run(["pgrep", "-f", "train_v5_phastcons_ensemble.py"], capture_output=True, text=True)
print("ALIVE_PIDS:", r.stdout.strip() or "NONE")
if os.path.exists("/content/v5_train.log"):
    lines = open("/content/v5_train.log", "r", errors="ignore").readlines()
    print(f"LOG_LINES={len(lines)}")
    print("".join(lines[-25:]))
else:
    print("NO_LOG_YET")
