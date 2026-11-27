"""GRU scorer (ported from the original draft, which never ran: it imported ``from PM import PM`` and
read config keys that no config defined)."""
from __future__ import annotations

from types import SimpleNamespace

from models.GRU import GRU

from .PM import PM


class PM_GRU(PM):
    def _build_model(self):
        mc = self.args.model_config
        cfg = SimpleNamespace(
            enc_in=self.data_all.n_features,
            c_out=mc.get("c_out", 1),
            d_model=mc.get("hidden_size"),
            e_layers=mc.get("num_layers"),
            dropout=mc.get("dropout"),
            d_ff=mc.get("d_ff"),
        )
        return GRU(cfg).float()

    def _predict(self, x, x_dec):
        return self.model(x)[:, 0]
