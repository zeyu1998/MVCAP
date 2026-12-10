# MVCAP · Motion Vision CAPTCHA

**Invisible in Space, Visible in Time: Motion Vision CAPTCHA against GUI Agents**

Zeyu Zhang, Dingyi Rong, Zijian Chen, Zicheng Zhang, Xiongkuo Min, and Guangtao Zhai · ACM Multimedia 2026

[Paper (arXiv)](https://arxiv.org/abs/2609.27461) · [ACM](https://doi.org/10.1145/3767308.3835234) · **[Hugging Face Dataset](https://huggingface.co/datasets/Shawnzeyu/MVCAP-Bench)** · **[Browse paired videos](https://huggingface.co/datasets/Shawnzeyu/MVCAP-Bench/viewer/default/test)** · [Download ZIP](#download-mvcap-bench) · [BibTeX](CITATION.bib)

Can a GUI agent read text, recognize an object, or identify a human action when the target emerges through motion? MVCAP-Bench tests this with **600 six-choice challenges**, 200 per level. Each challenge has a matched foreground-only control (MVCAP-Bench-FG) that shows the same target with the moving background removed.

## Examples

Each animation shows the **semantic target** on the left, the **MVCAP-Bench challenge** in the middle, and its **foreground-only control** on the right.

### L1 · Reading text from coherent motion

![L1 coherent motion: semantic target CAPTCHA, the motion-defined challenge, and its foreground-only control.](docs/examples/l1-main-vs-fg.gif)

[View the 30 fps video](docs/examples/l1-main-vs-fg.mp4)

The seven-letter word **CAPTCHA** is a custom illustration generated for this
gallery. The standard L1 benchmark uses four-character targets.

### L2 · Recognizing an object from structural motion

![L2 structural motion: a rotating motorbike semantic target, synchronized with the motion-defined challenge and its foreground-only control.](docs/examples/l2-main-vs-fg.gif)

[View the 30 fps video](docs/examples/l2-main-vs-fg.mp4) ·
[Semantic target GIF](docs/examples/l2-semantic-target.gif)

### L3 · Recognizing an action from biological motion

![L3 biological motion: an animated kicking human semantic target, synchronized with the motion-defined challenge and its foreground-only control.](docs/examples/l3-main-vs-fg.gif)

[View the 30 fps video](docs/examples/l3-main-vs-fg.mp4) ·
[Semantic target GIF](docs/examples/l3-semantic-target.gif)

[Sample details and source acknowledgments](docs/examples/README.md)

## Download MVCAP-Bench

[Explore the test split in your browser](https://huggingface.co/datasets/Shawnzeyu/MVCAP-Bench/viewer/default/test) or stream one pair in Python with the `datasets` package installed:

```python
from datasets import load_dataset

pairs = load_dataset("Shawnzeyu/MVCAP-Bench", split="test", streaming=True)
sample = next(iter(pairs.decode(False)))
print(sample["id"], sample["question"])
print(dict(zip("ABCDEF", sample["main_options"])))
```

Each row contains both videos (`main_video`, `fg_video`). The options can appear in a different order in each condition. Score the original challenge with `main_correct_label` and the control with `fg_correct_label`.

[Download the offline ZIP (1.82 GB)](https://github.com/zeyu1998/MVCAP/releases/download/bench-v1.0/mvcap-bench-offline-v1.0.zip) · [Release notes](https://github.com/zeyu1998/MVCAP/releases/tag/bench-v1.0) · [SHA-256 checksum](https://github.com/zeyu1998/MVCAP/releases/download/bench-v1.0/mvcap-bench-offline-v1.0.zip.sha256) · [Dataset guide](docs/BENCHMARK.md)

## Motion preprocessing results

With Farnebäck motion boundaries as preprocessing, GPT-5-mini answered **200/200** L1 questions correctly, **58/200** on L2, and **24/200** on L3 in six-choice offline evaluation.

[![Six-choice Pass@1 for five models on L1, L2 and L3](docs/motion-preprocessing.png)](docs/MOTION_PREPROCESSING.md)

[Evaluation protocol and accessible data table](docs/MOTION_PREPROCESSING.md)

## Quick start: L1 and its foreground-only control

The generators cover all three levels and their paired foreground-only controls. The paper uses `rigid_drift`. The repository also includes `perturbed_drift` and `random_walk` variants. See the [rendering parameters](docs/PARAMETERS.md) and [validation notes](docs/VALIDATION.md).

Use Python 3.10–3.12 and install FFmpeg with `libx264` support. Run all
commands from the repository root.

```bash
git clone https://github.com/zeyu1998/MVCAP.git
cd MVCAP
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ffmpeg -version

# A small generation run; use --num-samples 200 for the default dataset size.
python -m MVCAP_code.L1.generate_l1_dataset_rigid_drift --num-samples 3 --seed 42

# Regenerate the same semantic targets without the background carrier.
python -m ablation_study.A.generate_full_dataset --levels L1 --limit 3
python -m ablation_study.A.generate_vqa_files --levels L1
```

L1 outputs are written under `dataset/L1_text_dataset_rigid_drift/`.
FG outputs are written under
`ablation_study/A/datasets/L1_text_dataset_foreground_only/`.
The six-choice annotations contain explicit A–F labels and the correct label.

For Windows, activate the virtual environment with `.venv\Scripts\activate`.
FFmpeg must be on `PATH` on every platform. L1 searches standard system font
locations and falls back to Pillow's default font; install the same font on
each machine when comparing regenerated stimuli.

## Generate each level

| Level | Semantic target | Main generation guide | Additional local inputs |
|---|---|---|---|
| L1 | Four-character text | [L1 README](MVCAP_code/L1/README.md) | None |
| L2 | ShapeNet object category | [L2 README](MVCAP_code/L2/README.md) | Licensed ShapeNetCore archives |
| L3 | Human action | [L3 README](MVCAP_code/L3/README.md) | BABEL annotations, CMU/AMASS motion NPZs, neutral SMPL model |

Install `requirements-rendering.txt` for L2 and `requirements-l3.txt` for L3.
L2/L3 mesh rendering requires a working OpenGL context. On a Linux server
with an appropriate EGL/Mesa setup, set `PYOPENGL_PLATFORM=egl` **before**
starting Python. See the [pyrender offscreen-rendering guide](https://pyrender.readthedocs.io/en/latest/examples/offscreen.html)
for backend configuration.

The source inputs and model parameters must be obtained separately from
their official providers; see [THIRD_PARTY.md](THIRD_PARTY.md).

## Foreground-only generation

After generating the main data for the desired levels:

```bash
python -m ablation_study.A.generate_full_dataset --levels L1 L2 L3
python -m ablation_study.A.generate_vqa_files --levels L1 L2 L3
```

The FG generator retains source sample IDs, targets, and distractor metadata
while removing the dynamic background. Option assets remain in the main
dataset and are reused; they are not duplicated into the FG output folders.
See the [FG guide](ablation_study/A/README.md) for metadata paths and pairing.

## Reproducibility

- Default seed: `42`. Use a fresh output directory or `--overwrite` for a
  complete seeded regeneration; skipping existing videos changes which RNG
  draws are consumed for later videos.
- [docs/PARAMETERS.md](docs/PARAMETERS.md) records the main rendering parameters
  and entry points. Alternative motion regimes write to separate directories.
- The [offline benchmark download](docs/BENCHMARK.md) provides the fixed,
  curated samples for comparison with the paper. The generators create new
  stimuli; L3 curation and any reduction to 200 samples must be performed
  explicitly on the generated pool.
- Rendering can vary with fonts, source-asset versions, OpenGL drivers, and
  FFmpeg. Seeded regeneration is not a promise of byte-identical reproduction
  of the previously rendered benchmark.
- Main and FG six-choice exports can have different choice orders. Always
  use the correct label belonging to the condition being evaluated.

Run the asset-free generation checks with:

```bash
python -m unittest discover -s tests -v
```

These exercise L1 video generation, cross-process seed reproducibility, FG
pairing, video decoding, and six-choice annotation semantics. L2/L3 rendering
also needs the separately acquired inputs and rendering dependencies.

## Repository layout

```text
MVCAP_code/L1/        Text generation and configuration
MVCAP_code/L2/        ShapeNet selection, thumbnails, and challenge generation
MVCAP_code/L3/        Motion selection, challenge/option rendering, quiz assembly
ablation_study/A/    Foreground-only generation and annotation export
ablation_study/common.py
docs/PARAMETERS.md
tests/
```

## License and citation

MVCAP code and documentation are released under the [MIT License](LICENSE).
Third-party datasets, model parameters, and separately installed software
retain their own terms; see [THIRD_PARTY.md](THIRD_PARTY.md).

If you use MVCAP in your research, please cite [CITATION.bib](CITATION.bib)
and the source resources used to generate your stimuli.
