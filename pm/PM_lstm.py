"""LSTM / attention-LSTM (ALSTM) scorer."""
from __future__ import annotations

from types import SimpleNamespace

from models.LSTM import LSTM

from .PM import PM


class PM_LSTM(PM):
    """Uses the ``model_config`` dict from the JSON config. ``input_size`` is taken from the data
    (the original configs said 5 while the data had 13 features, which crashed)."""

    def _build_model(self):
        mc = self.args.model_config
        cfg = SimpleNamespace(
            enc_in=self.data_all.n_features,
            c_out=mc.get("c_out", 1),
            d_model=mc.get("hidden_size"),
            e_layers=mc.get("num_layers"),
            dropout=mc.get("dropout"),
            use_attn=mc.get("attention"),
            noise_level=mc.get("noise_level", 0.0),
            d_ff=mc.get("d_ff"),
        )
        return LSTM(cfg).float()

    def _predict(self, x, x_dec):
        return self.model(x)[:, 0]
