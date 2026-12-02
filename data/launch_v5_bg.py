import os, subprocess
for d in [
    "/content/immuno_apa_design/data_raw",
    "/content/immuno_apa_design/checkpoints/v2_production",
    "/content/immuno_apa_design/runs/v5_phastcons_ensemble",
    "/content/immuno_apa_design/immunoaso/models",
]:
    os.makedirs(d, exist_ok=True)
print("DIRS_OK")
