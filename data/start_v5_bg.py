import subprocess, os
os.makedirs("/content/immuno_apa_design/runs/v5_phastcons_ensemble", exist_ok=True)
logf = open("/content/v5_train.log", "w")
p = subprocess.Popen(
    ["python3", "-u", "/content/immuno_apa_design/train_v5_phastcons_ensemble.py"],
    stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
)
print(f"LAUNCHED_V5_BG PID={p.pid}")
