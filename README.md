# Physics-informed inversion of Rayleigh wave dispersion curves

**Aishwar Srivastava** · Applied Mathematics and Geomechanics Lab, IIT Indore · 9 February – 9 March 2026

How much does a physics constraint help a neural network recover subsurface properties from surface waves? This internship project studies a two-layer isotropic medium. A 1D convolutional network estimates five material and geometry parameters from one dispersion curve. A second, frozen network checks whether those estimates reproduce the observed wave speeds.

**Main finding.** In the internship experiments, a physics weight of 0.01 reduced the mean error for upper-layer thickness from 3.60% to 3.19%. Lower-layer velocity error increased slightly, and density errors changed little.

[Model](#model) · [Results](#results) · [Run a prediction](#run-a-prediction) · [Training](#training) · [Repository guide](#repository-guide)

## Model

Each example contains 80 pairs of frequency and Rayleigh phase velocity. The PyTorch data loader groups rows by sample ID and applies min–max normalization. The inverse network predicts one set of parameters per curve.

| Output | Physical quantity | Unit |
| --- | --- | --- |
| vs1, vs2 | Shear wave velocity in the upper and lower layers | m/s |
| den1, den2 | Density of the upper and lower layers | kg/m³ |
| h1 | Upper-layer thickness | m |

~~~mermaid
flowchart LR
    A["Dispersion curve<br/>80 frequency and velocity pairs"] --> B["1D CNN"]
    B --> C["Five estimated parameters"]
    C --> D["Frozen forward surrogate"]
    F["Frequency"] --> D
    D --> E["Predicted phase velocity"]
    E --> G["Physics loss"]
    A --> G
    C --> H["Data and ordering losses"]
    G --> I["Update inverse network"]
    H --> I
~~~

- **Inverse model** — [RayleighNet](nn/model.py) uses 16 convolutional filters of width 3, then dense layers of 128, 64 and 32 units before the five outputs.
- **Forward model** — [SurrogateNet](nn/surrogate.py) accepts the five estimated parameters and one frequency. Its hidden layers have 64, 128, 128 and 64 units. Training freezes its weights while preserving gradients to the inverse model.
- **Objective** — [loss.py](nn/loss.py) combines parameter error, a soft ordering penalty and the mean squared difference between observed and reconstructed phase velocities across the curve.

$$
L = L_{\mathrm{data}} + 0.1 L_{\mathrm{mono}} + \lambda L_{\mathrm{phys}}
$$

The ordering penalty compares separately normalized shear velocities. It can penalize a physically valid pair, so it does not guarantee the intended ordering in m/s.

## Results

The table reproduces Table 1 of the internship report (section 6.1, printed page 17). Values are test mean absolute percentage error (MAPE) in percent, reported as mean ± one standard deviation across five runs. Lower is better.

| Physics weight λ | vs1 | vs2 | den1 | den2 | h1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2.42 ± 0.30 | **2.84 ± 0.22** | 2.79 ± 0.11 | 3.69 ± 0.12 | 3.60 ± 0.50 |
| 0.001 | 2.38 ± 0.22 | 2.95 ± 0.21 | 2.80 ± 0.12 | 3.69 ± 0.11 | 3.57 ± 0.52 |
| 0.01 | **2.20 ± 0.21** | 2.97 ± 0.35 | **2.78 ± 0.13** | 3.69 ± 0.12 | **3.19 ± 0.21** |
| 0.1 | 2.22 ± 0.14 | 3.02 ± 0.29 | 2.79 ± 0.14 | 3.69 ± 0.11 | 3.29 ± 0.81 |

At λ = 0.01, the relative reduction in mean error versus λ = 0 was 9.1% for vs1 and 11.4% for h1. The lowest mean error for vs2 occurred at λ = 0. Setting λ to zero removes the surrogate term while retaining the ordering penalty in the published code.

**Reproducibility.** The repository contains individual checkpoints. It does not include the original five seeds, held-out split identifiers or a script for the full sweep. The current PyTorch metrics function evaluates the entire supplied dataset, including training examples. Its output should not be interpreted as a reproduction of the held-out results above.

## Run a prediction

Use a fresh clone and Python 3.11 or newer. The commands below use PowerShell. The included CSV and weights are sufficient for inference without MATLAB or retraining.

~~~powershell
git clone https://github.com/srivastavaaishwar2004-code/Neural-Network-PINNS-.git inversion_model
cd inversion_model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

From the repository root, start Python and run this example. It reads the first curve and prints the estimated parameters in physical units.

~~~python
import sys
sys.path.insert(0, "nn")
import pandas as pd
import torch
from dataset import normalize_curve, denormalize_label
from model import RayleighNet

rows = pd.read_csv("data/pinns_dataset(2000).csv", nrows=80)
assert rows["sample_id"].nunique() == 1
curve = torch.tensor(rows[["freq", "Vr"]].values, dtype=torch.float32)
model = RayleighNet()
weights = torch.load("saved_weights/best_model_2000.pt", map_location="cpu", weights_only=True)
model.load_state_dict(weights)
model.eval()
with torch.no_grad():
    prediction = denormalize_label(model(normalize_curve(curve).unsqueeze(0)))[0]
assert prediction.shape == (5,) and torch.isfinite(prediction).all()
print(dict(zip(["vs1", "vs2", "den1", "den2", "h1"], prediction.tolist())))
~~~

## Training

The scripts use paths relative to the **parent** of a folder named inversion_model. Run these commands from the activated environment after the setup above. Training overwrites the two PyTorch checkpoints in that clone. Keep a separate copy if you need the original weights.

~~~powershell
cd ..
New-Item -ItemType Directory -Force output
python inversion_model/nn/train_surrogate.py
python inversion_model/nn/train.py
~~~

Both scripts use Adam, a learning rate of 0.001, a maximum of 500 epochs and early stopping after 50 epochs without validation improvement. The surrogate uses batches of 64. The inverse model uses batches of 16, an 80/20 training-validation split and λ = 0.001 by default. The scripts split their datasets independently.

## Repository guide

| Location | Purpose |
| --- | --- |
| [data/](data/) | CSV and Excel inputs. The 2,000-curve CSV contains 160,000 rows. |
| [generate_data/](generate_data/) | MATLAB sampling and two-layer Rayleigh dispersion calculation. The generator defaults to 100 samples and writes a headerless CSV under invesion_model/data. Use the supplied labelled CSV for the Python workflow. |
| [nn/dataset.py](nn/dataset.py) | Curve grouping, normalization and conversion back to physical units |
| [nn/train_surrogate.py](nn/train_surrogate.py) · [nn/train.py](nn/train.py) | Forward surrogate and inverse model training |
| [nn/forward_solver.py](nn/forward_solver.py) | Standalone experimental residual calculation. The PyTorch training loop uses the learned surrogate instead. |
| [saved_weights/](saved_weights/) | Two PyTorch state dictionaries and a separate MATLAB checkpoint |
| [train_true_inverse_PINN.m](train_true_inverse_PINN.m) · [validation.m](validation.m) | Separate MATLAB experiment using individual frequency–velocity pairs. The reported CNN experiments use PyTorch. |

The MATLAB scripts retain their original working-directory assumptions. In the MATLAB training script, extracting numeric predictions before computing the dispersion residual breaks the gradient path for that term.

## Acknowledgements

This work was carried out at the Applied Mathematics and Geomechanics Lab, Indian Institute of Technology Indore, under the supervision of **Dr. Santanu Manna**. **Anurag Mishra** provided technical guidance and implementation support.

Source for the methods and reported results: Aishwar Srivastava, *Internship Report*, AMG Lab, IIT Indore, March 2026, sections 4–6.
