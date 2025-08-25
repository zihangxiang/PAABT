

# Privacy Audit as Bits Transmission: (Im)possibilities for Audit by One Run

## 1. Installation

First, install all required packages (by conda):

```bash
cd PAABT
conda env create -f environment.yml
conda activate PAABT_lib
```

## 2. Library Structure

- Main audit logic: `PA_as_BT/conversion.py`
- Trade-off function classes: `PA_as_BT/fdp.py`
- Example usage: `example.py`

## 3. How to Use

### Step 1: Import the Library

```python
from PA_as_BT import conversion, fdp
```

### Step 2: Prepare Your Parameters

- `p`: prior probability of input random bit (e.g., 0.5)
- `e_bar`: resultant bit error rate (e.g., 0.3)
- `n`: number of bits transmitted (e.g., 10000)
- `gamma`: confidence level (e.g., 1 - 0.95)
- `delta`: delta parameter in (eps, delta)-DP (e.g., 1e-5)
- `fdp`: fdp class instance describing the trade-off function (e.g., `fdp.GDP(sensitivity=1, std=1)`)

### Step 3: Run the Audit

```python
mech = fdp.GDP(sensitivity=1, std=1)

eps_ours = conversion.eps_from_error(
    p=p,
    e_bar=e_bar,
    n=n,
    gamma=gamma,
    delta=delta,
    fdp=mech
)
print(f'eps_ours: {eps_ours}')
```

### Step 4: (Optional) Compare with Steinke et al.

```python
eps_previous = conversion.eps_from_error_steinke(
    p=p,
    e_bar=e_bar,
    n=n,
    gamma=gamma,
    delta=delta,
    fdp=mech
)
print(f'eps_previous: {eps_previous}')
```

### Step 5: Run the Example

You can also run the provided example script:

```bash
python example.py
```

## 4. Citation

If you use this library in your work, please cite our paper:

```
@inproceedings{xiang2025privacy,
  title={Privacy Audit as Bits Transmission:(Im) possibilities for Audit by One Run},
  author={Xiang, Zihang and Wang, Tianhao and Wang, Di},
  booktitle={USENIX Security},
  year={2025}
}
```


