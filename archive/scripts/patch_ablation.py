import json

with open('E:/Masterarbeit/notebooks/esm_ablation.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

# Cell 7: add ESM-only feature col lists
cell7 = ''.join(nb['cells'][7]['source'])
addition = (
    "\n\n# ESM-only feature sets\n"
    "ESM_MEAN50  = mean50_cols  + tok50_cols  + ['esm_cosine_sim']\n"
    "ESM_MAX50   = max50_cols   + tokx50_cols + ['esm_cosine_sim']\n"
    "ESM_MEAN100 = mean100_cols + tok100_cols + ['esm_cosine_sim']\n"
    "print(f'ESM-only counts -- mean50: {len(ESM_MEAN50)}, max50: {len(ESM_MAX50)}, mean100: {len(ESM_MEAN100)}')"
)
nb['cells'][7]['source'] = cell7 + addition

# Cell 9: use CUDA + add ESM-only runs
cell9 = ''.join(nb['cells'][9]['source'])
cell9 = cell9.replace("n_jobs=-1", "device='cuda'")
old_last = "results['pca100']   = run_experiment(pairs_m100, COMB_MEAN100, 'B — Mean PCA-100',       cfg, SEED)"
new_last = (
    "results['pca100']   = run_experiment(pairs_m100, COMB_MEAN100, 'B — Mean PCA-100',       cfg, SEED)\n"
    "results['esm_m50']  = run_experiment(pairs_m50,  ESM_MEAN50,   'C — ESM-only mean PCA-50',  cfg, SEED)\n"
    "results['esm_x50']  = run_experiment(pairs_x50,  ESM_MAX50,    'D — ESM-only max PCA-50',   cfg, SEED)\n"
    "results['esm_m100'] = run_experiment(pairs_m100, ESM_MEAN100,  'E — ESM-only mean PCA-100', cfg, SEED)"
)
cell9 = cell9.replace(old_last, new_last)
nb['cells'][9]['source'] = cell9

# Clear outputs
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        cell['outputs'] = []
        cell['execution_count'] = None

with open('E:/Masterarbeit/notebooks/esm_ablation.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print('Done')
