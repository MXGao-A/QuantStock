# Experimental (not run)

`PM_gcn.py` and `PM_diffusion.py` are drafts from the April 2025 version. They were never runnable
(`from PM import PM` fails, `self.logger` is used before it exists, and they read config keys such as
`epochs`, `weight_decay` and `early_stopping_patience` that no config defines), and they have not been
ported to the masked point-in-time data interface in `stock_data_handle.py`. The diffusion model also
needs `denoising_diffusion_pytorch`, which is not in `requirements.txt`. They are kept for reference only.
The GRU draft that used to live here has been ported to `pm/PM_gru.py`.
