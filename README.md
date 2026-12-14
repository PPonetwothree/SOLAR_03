# 03 · Solar Flare Forecasting using Deep Learning

**Paper:** [paper/solar_flare_forecasting_paper.pdf](paper/solar_flare_forecasting_paper.pdf) (with bootstrap confidence intervals over active regions; `python scripts/bootstrap_ci.py swansf`).

**Project page:** [docs/index.html](docs/index.html), published at https://pponetwothree.github.io/SOLAR_03/ once GitHub Pages is enabled (Settings → Pages → branch `main`, folder `/docs`).

Forecast whether a solar active region will produce an **M- or X-class flare
in the next 24 hours** from 12 hours of its magnetic-field history, and
compare recurrent and convolutional neural networks with the classical
approach (logistic regression on SDO/HMI SHARP magnetic parameters).

Two data sources share one pipeline:

* **Synthetic active regions** (default, no download): a physics-motivated
  simulator of flux emergence, free-energy build-up and stochastic flaring,
  observed through SHARP-like parameters. Runs anywhere in minutes.
* **SWAN-SF** (real data): the benchmark of 331k SHARP time series from
  SDO/HMI, 2010–2018, labelled with GOES flares (Angryk et al. 2020).

**Headline:** on real data, logistic regression on SHARP parameters (TSS
0.872) beats an LSTM (0.853) and a 1D CNN (0.821); on the simulator,
logistic regression with trend features ties the LSTM (0.908 vs 0.903).

![timeline](results/synthetic/timeline.png)

## Quickstart

```bash
pip install -r requirements.txt

python -m flaredl.train --model lstm      # LSTM on the 12 h history        (~9 min on 1 CPU core)
python -m flaredl.train --model cnn1d     # dilated 1D CNN (TCN)            (~6 min)
python -m flaredl.train --model mlp       # last time step only             (seconds)
python -m flaredl.evaluate --runs runs/synthetic/lstm runs/synthetic/cnn1d runs/synthetic/mlp
```

Plots and `metrics.json` land in `results/synthetic/`. Trained checkpoints are
included in `runs/`, so you can skip straight to `evaluate`. The three
classical baselines are fitted inside `evaluate` (seconds).

## The physics in six steps

**1. Where flares come from.** Sunspot groups (active regions, ARs) are
places where bundles of magnetic flux, carried up by convection, break through
the photosphere. A flare is the sudden release of energy stored in the
coronal magnetic field above them: field lines reconnect, accelerate
particles and heat plasma to ~10 MK, which glows in soft X-rays.

**2. Free energy.** Only the energy *above* that of the potential
(current-free) field with the same boundary flux can be released:
$E_\text{free} = \int (B^2 - B_\text{pot}^2)/8\pi\, dV$. It is built up when
footpoints are sheared and twisted, and above all when new flux emerges next
to old flux of opposite polarity ("δ-spots"), which creates strong-gradient,
highly sheared **polarity inversion lines** (PILs). Big flares need big
reservoirs: an X-class flare releases ~$10^{32}$ erg.

**3. Flares are stochastic.** At any time an AR flares at some rate, and
flare energies follow a power law, $dN/dE \propto E^{-1.8}$. Most flares are
small, and the largest possible one is limited by the free energy available.
New flux emergence acts as a trigger. This is why forecasts are
probabilities, and why even a perfect model cannot reach a skill of 1.

**4. GOES classes.** Flares are graded by the peak 1–8 Å X-ray flux measured
by the GOES satellites: C = $10^{-6}$, M = $10^{-5}$, X = $10^{-4}$ W m⁻².
M and X flares can disrupt HF radio, GPS and satellites and raise radiation
doses on polar flights and in space. They are rare: in SWAN-SF, only about 2%
of 12 h windows are followed by one.

**5. What we can measure.** We cannot see coronal free energy or currents.
SDO's Helioseismic and Magnetic Imager (HMI) measures the photospheric vector
magnetic field every 12 minutes, and the SHARP pipeline (Bobra et al. 2014)
condenses each AR into ~25 parameters: total unsigned flux `USFLUX`, current
helicity `TOTUSJH`, vertical current `TOTUSJZ`, photospheric excess (free)
energy proxy `TOTPOT`/`MEANPOT`, shear angle `MEANSHR`/`SHRGT45`, currents
near the PIL `SAVNCPP`/`ABSNJZH`, and Schrijver's $R$ (`R_VALUE`), the
unsigned flux near strong-gradient PILs. Each is a proxy for "how much free
energy, how concentrated". Measurements degrade towards the solar limb
(projection effects), and SHARP values span ~20 decades, so we use
$\text{sign}(x)\log_{10}(1+|x|)$.

**6. The simulator.** `flaredl/physics.py` turns those ideas into a generator:
flux emerges along a logistic curve and decays; some ARs develop a δ-spot
episode that injects shear; free energy follows
$\dot q = \text{injection}(t) - q/\tau_\text{relax} - \text{flare losses}$
(with $q=E_\text{free}/E_\text{pot}$); flares fire as a Poisson process whose
rate grows with $E_\text{free}$ and with the flux emergence rate, with
energies drawn from the truncated power law, and $F_\text{GOES} \approx
10^{-5}\,(E/10^{31}\text{erg})$ W m⁻². The SHARP-like observables are noisy
functions of the hidden state, with limb degradation, AR-to-AR systematic
scatter, and a hidden per-AR "trigger" factor that no observable reveals. It
is qualitative: good for learning the forecasting problem, not for science.

## The task

Each sample is a 12 h history (60 steps × 12 min) of $F$ parameters
(10 synthetic, 24 in SWAN-SF), label 1 if the AR produces a flare ≥ M1.0 in
the following 24 h. Splits are **by active region** (synthetic: different
random seeds; SWAN-SF: different partitions, i.e. different years). Random
splits of overlapping windows from the same AR leak the answer and are the
most common way flare forecasting papers overstate their skill.

| Method | Input | Idea | Params |
|---|---|---|---|
| `lstm` | 12 h history | recurrent net; final state + current values → logit | 72k |
| `cnn1d` | 12 h history | dilated temporal convolutions (TCN), receptive field ~6 h, global + last-step pooling | 49k |
| `mlp` | last step | neural net on a snapshot | 5k |
| `logreg_trend` | last step + 12 h mean, std, slope | classical model with hand-made history features | 41 |
| `logreg` | last step | logistic regression on SHARP parameters (Bobra & Couvidat 2015 used an SVM) | 11 |
| `rvalue` | `R_VALUE` only | Schrijver (2007): a single physical parameter | 0 |

### Scores

Rare events make accuracy useless (always forecasting "no flare" is 95%
accurate). The field uses:

* **TSS** (true skill statistic) $= \text{TPR} - \text{FPR}$, from −1 to 1.
  Independent of the event rate, so it can be compared across datasets and
  solar-cycle phases (Bloomfield et al. 2012). The headline metric.
* **HSS2** (Heidke skill score): improvement over random forecasts with the
  same event rate. Depends on the event rate.
* **AUC**: threshold-free ranking quality.
* **BSS** (Brier skill score): are the *probabilities* right, compared with
  always forecasting the climatological rate?

Every method's yes/no threshold is chosen to maximise TSS on the validation
set and then applied once to the test set.

## Results (synthetic)

Test set: 1,000 unseen ARs, 28,477 windows, 4.9% followed by an M/X flare.

| Method | TSS | HSS2 | AUC | BSS | POD | FAR |
|---|---|---|---|---|---|---|
| LSTM | 0.903 | 0.528 | 0.985 | 0.557 | 0.981 | 0.607 |
| 1D CNN | 0.896 | 0.550 | 0.984 | 0.541 | 0.966 | 0.584 |
| MLP (last step) | 0.885 | 0.506 | 0.983 | 0.545 | 0.968 | 0.625 |
| LogReg + trends | **0.908** | **0.560** | **0.987** | **0.593** | 0.977 | 0.578 |
| LogReg (last step) | 0.879 | 0.509 | 0.982 | 0.520 | 0.961 | 0.621 |
| R-value only | 0.620 | 0.162 | 0.875 | n/a | 0.933 | 0.867 |

![skill](results/synthetic/skill.png)

What this shows:

- **History helps, a little.** Models that see the 12 h history (LSTM, CNN,
  LogReg + trends) beat their snapshot counterparts by ~0.02–0.03 TSS,
  because the flare rate depends on flux *emergence* and free energy *build-up*,
  which are trends.
- **Deep learning does not beat a well-built linear model here.** Logistic
  regression with three hand-made trend features per parameter ties the
  LSTM. This matches the real-data literature: in head-to-head comparisons
  (e.g. Leka et al. 2019, the flare forecasting benchmark of 19 methods),
  neural nets rarely beat simple statistical models on SHARP parameters by
  much. The physics (how big, how sheared, how fast is it growing) is mostly
  captured by a few numbers.
- **One physical parameter gets you most of the way.** `R_VALUE` alone
  reaches TSS 0.62. Size matters most: the extensive parameters (`USFLUX`,
  `TOTUSJH`, `TOTPOT`) separate flaring from quiet ARs better than intensive
  ones like the mean shear.
- **High TSS, high false alarm ratio.** A TSS-optimal threshold catches ~97%
  of flares but ~60% of "flare" forecasts are false alarms. TSS rewards
  this trade, which suits operators who must not miss an X flare; HSS2 and
  BSS penalise it. Which threshold you choose is a policy decision.
- **Probabilities are calibrated** (BSS > 0.5 and the reliability curves
  sit near the diagonal), because the networks were trained with plain
  cross-entropy. `--pos-weight 20` would raise recall at low thresholds but
  inflate the probabilities.

![roc](results/synthetic/roc.png) ![reliability](results/synthetic/reliability.png)

The timeline at the top replays hourly forecasts across one simulated AR's
passage over the disk: probabilities rise as flux emerges and free energy
builds up, peak during the M-flare period, then decay slowly. The decay lags
the hidden free energy because, after a big flare, the observable proxies
(size, currents) change less than the reservoir did. That is the real-world
"forecasts stay high after the big one" problem.

## Real data: SWAN-SF

SWAN-SF (Angryk et al. 2020, Harvard Dataverse doi:10.7910/DVN/EBCFKM) holds
331k multivariate time series of SHARP parameters, 2010–2018, split into five
partitions by time. Each file is one 12 h window of one AR; its name starts
with the GOES class of the largest flare in the following 24 h.

```bash
# 1. download partition1..5 *.tar.gz (5.7 GB) from the Dataverse page into data/swan-sf/ and extract
#    (on Windows, ':' in file names must be replaced by '%3A' when extracting)
# 2. convert to compact npz (signed-log, float16; 20-60 min per partition, ~97 MB in total)
python scripts/prepare_swansf.py --root data/swan-sf --out data
# 3. train on partitions 1+2, select on 3, test on 4+5
python -m flaredl.train --source swansf --model lstm
python -m flaredl.train --source swansf --model cnn1d
python -m flaredl.evaluate --source swansf --runs runs/swansf/lstm runs/swansf/cnn1d
```

### Results on SWAN-SF

Train: partitions 1+2 (162,049 windows, 2010–2013, 1.6% flaring); validation:
partition 3 (42,510); test: partitions 4+5 (126,626 windows, 1.7% followed by
an M/X flare). Converted data: 331,185 windows, 6,194 M/X; every CSV parsed.
Training takes ~16 min (LSTM) and ~9 min (CNN) on 2 CPU cores. Test years (2014–2018) never appear in training (2010–2013).

| Method | TSS | HSS2 | AUC | BSS | POD | FAR |
|---|---|---|---|---|---|---|
| LSTM | 0.853 | 0.204 | 0.972 | 0.247 | 0.966 | 0.871 |
| 1D CNN | 0.821 | 0.222 | 0.966 | 0.252 | 0.917 | 0.859 |
| MLP (last step) | 0.844 | 0.223 | 0.972 | 0.277 | 0.943 | 0.858 |
| LogReg + trends | 0.867 | 0.245 | 0.979 | 0.339 | 0.957 | 0.845 |
| LogReg (last step) | **0.872** | **0.278** | **0.980** | **0.347** | 0.948 | 0.823 |
| R-value only | 0.826 | 0.191 | 0.968 | n/a | 0.943 | 0.878 |

![skill](results/swansf/skill.png)

What real data adds to the synthetic story:

- **The simplest learned model wins.** Logistic regression on the last
  time step has the best score on every metric. The neural nets are 0.02–0.05
  TSS behind, and the LSTM's extra history does not pay off on unseen years.
- **The networks memorise.** Training loss keeps falling while validation
  AUC on other years stalls (LSTM) or degrades (CNN, from 0.95 after one epoch
  to 0.87). SWAN-SF windows overlap heavily (consecutive windows of the same
  region share 11 h 48 min of history), so there are far fewer independent
  examples than 162k, and only ~2,600 flaring windows from a few hundred
  regions. The checkpoints kept are the best-validation epochs (LSTM epoch
  2, CNN epoch 1). Early stopping, more dropout, or training on one window
  per region-day are the fixes to try.
- **One physical number is a strong baseline.** Schrijver's R alone
  reaches TSS 0.83, almost the networks' level, which says most of the
  signal is "is there a large, strong-gradient polarity inversion line".
- **TSS hides a lot of false alarms.** At the TSS-optimal threshold ~95% of
  flares are caught but ~85% of alarms are false, because flares are rare
  (1.7%). HSS2 (0.2–0.28) and BSS (0.25–0.35) show how far from a usable
  yes/no forecast this still is. These TSS values are in line with
  published SWAN-SF and SHARP results (0.75–0.9); differences come from
  splits, label definitions and how windows are sampled.

![training](results/swansf/training.png) ![reliability](results/swansf/reliability.png)

The converted data is published as a release asset of this repo (`data-v1`),
so you can skip the download and conversion:

```bash
mkdir -p data && cd data && gh release download data-v1 --repo PPonetwothree/SOLAR_03 && cd ..
```


## Project layout

```
flaredl/
  physics.py     active-region simulator: flux emergence, free energy, stochastic flares, SHARP-like observables
  data.py        windowing, labels (>= M1 within 24 h), synthetic + SWAN-SF loaders, AR-disjoint splits
  models.py      LSTM, dilated 1D CNN (TCN), MLP (PyTorch)
  baselines.py   R-value threshold, logistic regression (snapshot and with trend features)
  metrics.py     TSS, HSS2, AUC, Brier skill score, TSS-optimal threshold
  train.py       training loop (AdamW + one-cycle LR), threshold chosen on validation
  evaluate.py    test-set scores, skill / ROC / reliability / timeline plots
scripts/
  prepare_swansf.py   SWAN-SF CSVs -> data/swansf_partition{k}.npz
runs/            trained checkpoints and training histories (synthetic/ and swansf/)
results/         plots and metrics.json per data source (synthetic/ and swansf/)
docs/            project page (GitHub Pages)
```

Useful knobs (`python -m flaredl.train -h`): `--epochs`, `--n-ars` (train/val/test
AR counts), `--pos-weight`, `--device cuda`. Simulator knobs live in
`physics.ARConfig` (flare power-law slope, rate, noise, hidden activity).

## Ideas to extend

- **Remove the hidden factor** (`ARConfig(hidden_activity=0)`) and noise, and
  see how close to TSS = 1 the models get: that gap is the irreducible
  randomness of flaring.
- **Class imbalance tricks.** Compare `--pos-weight`, undersampling and
  focal loss; check what each does to TSS vs BSS.
- **Flare history as a feature.** Recent flaring is one of the strongest
  real predictors ("persistence"); the SWAN-SF CSVs include past-flare
  columns (BFLARE, CFLARE, MFLARE, XFLARE) that `prepare_swansf.py` drops.
- **Fight the overfitting.** Early stopping on validation TSS, one window per
  region per day, stronger dropout or weight decay, data augmentation by
  noise injection; see whether the networks then beat logistic regression.
- **Images.** Train a CNN on HMI magnetogram cutouts (SDOML dataset, or
  JSOC via `drms`) and see whether it finds anything beyond SHARP parameters.
- **Operational setting.** Real forecasts only use data available at the
  time and must handle ARs near the limb. Evaluate on near-limb windows
  separately.

## References

- M. G. Bobra et al., *The Helioseismic and Magnetic Imager (HMI) Vector Magnetic Field Pipeline: SHARPs*, Solar Physics 289, 3549 (2014)
- M. G. Bobra & S. Couvidat, *Solar flare prediction using SDO/HMI vector magnetic field data with a machine-learning algorithm*, ApJ 798, 135 (2015)
- R. A. Angryk et al., *Multivariate time series dataset for space weather data analytics*, Scientific Data 7, 227 (2020) (SWAN-SF)
- C. J. Schrijver, *A characteristic magnetic field pattern associated with all major solar flares*, ApJ 655, L117 (2007)
- D. S. Bloomfield et al., *Toward reliable benchmarking of solar flare forecasting methods*, ApJ 747, L41 (2012)
- K. D. Leka et al., *A comparison of flare forecasting methods. II/III*, ApJ 881, 101 (2019)
- M. J. Aschwanden et al., *Global energetics of solar flares*, ApJ 836, 17 (2017)
- A. G. Emslie et al., *Global energetics of thirty-eight large solar eruptive events*, ApJ 759, 71 (2012)
- N. Nishizuka et al., *Deep Flare Net (DeFN)*, ApJ 858, 113 (2018); H. Liu et al., *Predicting solar flares using a long short-term memory network*, ApJ 877, 121 (2019)
