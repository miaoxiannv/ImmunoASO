import os
for d in ['immunoaso/csrc','immunoaso/models','immunoaso/pipeline','checkpoints/v2_production','runs/phase2_whole_genome']:
    os.makedirs('/content/immuno_apa_design/' + d, exist_ok=True)
print('PHASE2_DIRS_OK')
