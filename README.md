# Physics-Informed DeepONet for 1D Biot Consolidation

This repository preserves the original neural operator implementation used
in the undergraduate thesis. It predicts displacement and pore pressure
from two source functions and two initial profiles.

The [consolidated Biot project](https://github.com/gustavoddoki/poroelasticity-pi-deeponet)
contains the newer hybrid PI-MIONet, trained weights and reproducible
benchmarks. The [companion numerical repository](https://github.com/gustavoddoki/Poroelasticity-NumericalMethods)
contains the original Gauss-Seidel implementation.

## Biot model

On the one-dimensional domain $0 \le x \le L$, displacement $u$ and pore
pressure $p$ satisfy

```math
-Eu_{xx}+p_x=U,\qquad u_{xt}-Kp_{xx}=P.
```

Here $E$ is the elastic modulus, $K$ is the hydraulic conductivity, $U$ is
the body-force source and $P$ is the fluid source. The boundary conditions
are $u_x(0,t)=p(0,t)=0$ and $u(L,t)=p_x(L,t)=0$. The initial profiles are
$u(x,0)=u_0(x)$ and $p(x,0)=p_0(x)$.

## Architecture and training

Four branch networks encode samples of $U$, $P$, $u_0$ and $p_0$. A trunk
network encodes the query coordinates $(x,t)$. The model combines these
representations to predict $u(x,t)$ and $p(x,t)$.

TensorFlow automatic differentiation provides the derivatives for the loss.
The objective combines PDE residuals with boundary and initial condition
penalties. The script logs errors against manufactured solutions for
monitoring.

| File | Role |
| --- | --- |
| [CreateModel.py](CreateModel.py) | Builds the branch and trunk networks |
| [CreateSample.py](CreateSample.py) | Generates manufactured inputs and collocation points |
| [ComputeLossFunction.py](ComputeLossFunction.py) | Evaluates the physics loss and diagnostic errors |
| [main.py](main.py) | Runs the TensorFlow training loop and saves logs and models |

## Reproducing the experiments

The original driver imports TensorFlow, NumPy and pandas. It defines the
material parameters and training schedule directly in the script. The
checked-in defaults use $E=K=1$, 51 spatial sensors and 101 temporal sensors.
The original environment is unpinned and the saved models are absent from
this repository.

The original sampler selects a random collocation time and evaluates the
pointwise source at $t=1$. The consolidated implementation corrects this
time mismatch. Use its [training guide](https://github.com/gustavoddoki/poroelasticity-pi-deeponet/blob/main/TRAINING.md)
for the maintained reproduction workflow.
