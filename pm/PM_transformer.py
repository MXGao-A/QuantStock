"""Transformer encoder-decoder scorer (architecture adapted from StockFormer, see README credits)."""
from __future__ import annotations

from models.Transformer_dir.transformer import Transformer_base as Transformer

from .PM import PM


class PM_Transformer(PM):
    def _build_model(self):
        n_feat = self.data_all.n_features          # enc_in/dec_in follow the data, not the JSON
        a = self.args
        return Transformer(n_feat, n_feat, a.c_out, a.d_model, a.n_heads, a.e_layers, a.d_layers,
                           a.d_ff, a.dropout, a.activation).float()

    def _predict(self, x, x_dec):
        _, _, out = self.model(x, x_dec)            # [M, 1, c_out]
        return out[:, 0, 0]
