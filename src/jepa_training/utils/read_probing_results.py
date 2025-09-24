from glob import glob
from os.path import join as pj

from torch_data_loading.utils.io_utils import read_file

target_directory = "/nvme_cache/MachineLearningModels/"


def _best_per_architecture(dictionary: dict[str, dict[str, float]]):
    arch = dict()
    for k, v in dictionary.items():
        if k == "best":
            arch[k] = v
            continue

        arch_key = k.split("_LR")[0]
        if arch_key not in arch:
            arch[arch_key] = v
            continue

        for j, u in v.items():
            if j == "loss":
                arch[arch_key][j] = min(u, arch[arch_key][j])
            else:
                arch[arch_key][j] = max(u, arch[arch_key][j])

    for v in arch.values():
        if "epoch" in v:
            v.pop("epoch")

    return arch


def open_jsons(partition: str = "dev"):
    files_old = glob(pj(target_directory, "*", "probing", "*", "model_weights", f"best_{partition}_probe_metrics.json"))
    data = {(f.split("/")[-5], f.split("/")[-3]): _best_per_architecture(read_file(f)) for f in files_old}
    files = glob(
        pj(target_directory, "*", "probing", "*", "*", "model_weights", f"best_{partition}_probe_metrics.json")
    )
    data.update({(f.split("/")[-6], f.split("/")[-3]): _best_per_architecture(read_file(f)) for f in files})
    models, datasets = zip(*data)
    return {d: {m: v for ((m, d_), v) in data.items() if d_ == d} for d in set(datasets)}


dev_files = open_jsons()
test_files = open_jsons("test")

full = {d: (v, test_files[d]) for d, v in dev_files.items()}

"""
# TODO: Automate table print.
for dataset, (dev, test) in full.items():
    for encoder_type, stats in dev.items():
        print('||'.join(for probe_type in))
"""
