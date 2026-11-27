# Experimental (not run)

`PM_gru.py`, `PM_gcn.py` and `PM_diffusion.py` are drafts from the original project. They were never
runnable there (`from PM import PM` fails, `self.logger` is used before it exists, and they read config
keys such as `epochs`, `weight_decay` and `early_stopping_patience` that no config defines), and they have
not been ported to the masked point-in-time data interface in `stock_data_handle.py`. They are kept for
reference only; the matching architectures are in `models/` (GRU, GCN, GAT, TCN, Mamba, diffusion).
