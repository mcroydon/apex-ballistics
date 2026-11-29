#!/usr/bin/env python3
"""
Standalone PyTorch Physics-Informed Residual Surrogate Trainer for `apex-ballistics-aero::AeroResidualNet`.

Trains a compact 2-hidden-layer SiLU MLP (9 -> H -> H -> 5) predicting residual corrections
[delta_cd0, delta_cl_alpha, delta_cm_alpha0, delta_cm_q, delta_cm_p_alpha0] on top of the
ARBRL-TR-02293 McDrag / McCoy physics baseline using CFD (OpenFOAM / SU2) or BRL/Doppler CSV data,
with physics smoothness & transonic gradient regularization, then exports a weight pack directly
loadable by `AeroResidualNet::from_weight_pack` in Rust / WebAssembly.

Expected CSV columns:
  l_d, ln_d, lbt_d, db_d, dm_d, rt_r, mach, d_cd0, d_cla, d_cma0, d_cmq, d_cmpa0
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

try:
    import torch
    import torch.nn as nn
except ImportError as exc:
    raise SystemExit(
        "PyTorch is required to run training: `pip install torch`.\n"
        "(Note: the Rust/WASM inference engine in `apex-ballistics-aero` has ZERO ML dependencies.)"
    ) from exc


CAPS = [0.15, 0.80, 1.20, 4.00, 0.60]


def featurize(row: list[float]) -> list[float]:
    l_d, ln_d, lbt_d, db_d, dm_d, rt_r, mach = row
    phi1 = math.exp(-(((mach - 0.95) / 0.055) ** 2))
    phi2 = math.exp(-(((mach - 1.05) / 0.095) ** 2))
    return [
        (l_d - 4.2) / 1.5,
        (ln_d - 2.2) / 0.8,
        (lbt_d - 0.6) / 0.4,
        (db_d - 0.84) / 0.15,
        (dm_d - 0.16) / 0.10,
        (rt_r - 0.75) / 0.25,
        (mach - 1.5) / 1.0,
        phi1,
        phi2,
    ]


class AeroResidualNetPyTorch(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.hidden = hidden
        self.fc1 = nn.Linear(9, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 5)
        self.act = nn.SiLU()
        self.register_buffer("caps", torch.tensor(CAPS, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(x))
        h = self.act(self.fc2(h))
        return self.caps * torch.tanh(self.fc3(h))


def export_weight_pack(model: AeroResidualNetPyTorch, label: str, out_path: Path) -> None:
    def fmt(t: torch.Tensor) -> str:
        return ",".join(f"{v:.8f}" for v in t.detach().cpu().reshape(-1).tolist())

    lines = [
        f"label={label}",
        f"hidden={model.hidden}",
        f"caps={fmt(model.caps)}",
        f"w1={fmt(model.fc1.weight)}",
        f"b1={fmt(model.fc1.bias)}",
        f"w2={fmt(model.fc2.weight)}",
        f"b2={fmt(model.fc2.bias)}",
        f"w3={fmt(model.fc3.weight)}",
        f"b3={fmt(model.fc3.bias)}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported Rust/WASM weight pack to {out_path} ({out_path.stat().st_size} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train gray-box PINN residual aero surrogate")
    parser.add_argument("--data", type=Path, required=True, help="Training CSV path")
    parser.add_argument("--out", type=Path, default=Path("aero_surrogate.weights"))
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--label", type=str, default="CFD-Trained Gray-Box PINN")
    args = parser.parse_args()

    xs, ys = [], []
    with args.data.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            geom_m = [
                float(r["l_d"]),
                float(r["ln_d"]),
                float(r["lbt_d"]),
                float(r["db_d"]),
                float(r["dm_d"]),
                float(r["rt_r"]),
                float(r["mach"]),
            ]
            xs.append(featurize(geom_m))
            ys.append(
                [
                    float(r["d_cd0"]),
                    float(r["d_cla"]),
                    float(r["d_cma0"]),
                    float(r["d_cmq"]),
                    float(r["d_cmpa0"]),
                ]
            )

    x_t = torch.tensor(xs, dtype=torch.float64, requires_grad=True)
    y_t = torch.tensor(ys, dtype=torch.float64)

    model = AeroResidualNetPyTorch(hidden=args.hidden).double()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        pred = model(x_t)
        data_loss = nn.functional.mse_loss(pred, y_t)
        # Physics smoothness regularization: penalize unphysical high-frequency oscillations wrt Mach
        grad_x = torch.autograd.grad(pred.sum(), x_t, create_graph=True)[0]
        smooth_loss = 1e-4 * (grad_x[:, 6] ** 2).mean()
        loss = data_loss + smooth_loss
        loss.backward()
        opt.step()
        if epoch % 300 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:4d} | data_mse={data_loss.item():.6f} | smooth={smooth_loss.item():.6f}")

    export_weight_pack(model, args.label, args.out)


if __name__ == "__main__":
    main()
