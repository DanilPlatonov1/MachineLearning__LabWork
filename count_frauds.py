from mlproject.config import load_config, paths
from mlproject import data as data_mod

cfg = load_config()
p = paths(cfg)
s = data_mod.load_splits(cfg, p)
print("train:", s["train"]["Class"].sum())
print("val:", s["val"]["Class"].sum())
print("test:", s["test"]["Class"].sum())