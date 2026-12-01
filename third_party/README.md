# Third-party model code (baselines)

Used only by `baselines.py` to re-train EGE-UNet and UltraLight VM-UNet under the HaRS-Mamba protocol.
HaRS-Mamba itself does not depend on anything in this folder.

| File | Origin | Licence |
|---|---|---|
| `egeunet_official.py` | EGE-UNet, `models/egeunet.py`, https://github.com/JCruan519/EGE-UNet | Apache-2.0 (`EGE-UNet_LICENSE.txt`) |
| `egeunet.py` | made by `make_egeunet.py`: `trunc_normal_` from `torch.nn.init` instead of timm; logits instead of sigmoid outputs | Apache-2.0 |
| `ultralight_official.py` | UltraLight VM-UNet, `models/UltraLight_VM_UNet.py`, https://github.com/wurenkai/UltraLight-VM-UNet | MIT (`UltraLight_LICENSE.txt`) |
| `ultralight.py` | made by `make_mamba_baselines.py`: `trunc_normal_` from torch, logits, and the four PVM groups passed through the shared Mamba layer as one batch (identical result) | MIT |
| `mamba_simple_v120.py`, `selective_scan_interface_v120.py` | state-spaces/mamba v1.2.0, https://github.com/state-spaces/mamba | Apache-2.0 (`mamba_LICENSE.txt`) |
| `mamba_shim/` | made by `make_mamba_baselines.py`: `mamba_simple.py` verbatim; `selective_scan_ref` verbatim; `selective_scan_fn` replaced by `scan_chunked.py`; `causal_conv1d` disabled so Mamba uses its `nn.Conv1d` path | Apache-2.0 |
| `scan_chunked.py` | this work: chunked closed-form evaluation of the same selective-scan recurrence in pure PyTorch (no CUDA extension) | — |
| `check_scan.py` | outputs, last state and all gradients of `scan_chunked` vs `selective_scan_ref` (max. relative difference 3.7e-5 in float32) | — |
| `check_pvm_batch.py` | batched vs sequential PVM groups (difference 6e-8) | — |

UltraLight VM-UNet needs `einops` (`pip install einops`); `mamba_ssm`, `causal_conv1d` and Triton are not needed.
