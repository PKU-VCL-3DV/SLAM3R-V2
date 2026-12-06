<h2 align="center">SLAM3R-V2: Globally Consistent Dense SLAM from Monocular RGB Videos</h2>

<p align="center">
  <a href="https://ly-kc.github.io/">Yuzheng Liu*</a>
  · <a href="https://siyandong.github.io/">Siyan Dong*†</a>
  · <a href="https://www.hjcheng0602.cn/">Jincheng Han</a>
  · <a href="https://www.ai.hku.hk/people/academic-staff/mayi">Yi Ma</a>
  · <a href="https://yanchaoyang.github.io/">Yanchao Yang</a>
  · <a href="https://baoquanchen.info/">Baoquan Chen†</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.05911">Paper</a> | <a href="https://huggingface.co/datasets/SLAM3R/SLAM3R-V2_Demo/blob/main/SLAM3R-V2_visual_results.mp4">Video</a>
</p>

<p align="center">
  <img src="media/teaser_pku.gif" width="49%" alt="PKU walkthrough reconstruction">
  <img src="media/teaser_villa.gif" width="49%" alt="Villa walkthrough reconstruction">
</p>

<p align="center">
<strong>SLAM3R-V2</strong> achieves globally consistent dense SLAM from monocular RGB videos in a <strong>purely feed-forward</strong> manner, unifying camera tracking, scene reconstruction, and loop closure through shared transformer backbones.
</p>

## TODO List

- [x] Release inference and visualization code.
- [x] Release pre-trained weights.
- [ ] Release evaluation code.
- [ ] Release training code.

## Installation

Clone this repository and create the environment:

```bash
git clone https://github.com/PKU-VCL-3DV/SLAM3R-V2 SLAM3R_V2
cd SLAM3R_V2

conda create -n slam3rv2 python=3.11
conda activate slam3rv2
# install torch according to your cuda version
pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

An NVIDIA GPU with native BF16 support is recommended; FP16 is used automatically otherwise.

For video visualization, also install:

```bash
pip install -r requirements-vis.txt
```

The renderer uses EGL.

## Model Weights

| Model | Base&nbsp;model | Training resolutions | Comment |
|---|---|---|---|
| [SLAM3R&#8209;V2&nbsp;(DA3)](https://huggingface.co/SLAM3R/SLAM3R-V2/blob/main/slam3r_v2_da3.pth) | [DA3&#8209;GIANT](https://huggingface.co/depth-anything/DA3-GIANT-1.1/blob/main/model.safetensors) | 504×504, 504×392, 504×336, 504×322, 504×280, 504×252 | Higher accuracy at slightly slower inference |
| [SLAM3R&#8209;V2&nbsp;(Omega)](https://huggingface.co/SLAM3R/SLAM3R-V2/blob/main/slam3r_v2_omega.pth) | [VGGT&#8209;Omega](https://huggingface.co/facebook/VGGT-Omega/blob/main/vggt_omega_1b_416_reproduce.pt) | 416×416, 480×368, 512×336, 512×320, 512×288 | Faster inference at slightly lower accuracy |

Download either model by running:

```bash
mkdir -p checkpoints
pip install -U huggingface_hub

# DA3 Giant
hf download SLAM3R/SLAM3R-V2 --include "slam3r_v2_da3.pth*" --local-dir checkpoints

# VGGT-Omega
hf download SLAM3R/SLAM3R-V2 --include "slam3r_v2_omega.pth*" --local-dir checkpoints
```

Both variants also require [dino_salad.ckpt](https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt). Download it to the same `checkpoints/` directory:

```bash
curl -fL \
  https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt \
  -o checkpoints/dino_salad.ckpt
```

## Demo

The [demo dataset on Hugging Face](https://huggingface.co/datasets/SLAM3R/SLAM3R-V2_Demo/tree/main) contains walkthrough data for the SLAM demo and office images for the replay demo.

| Sample | Download | Input path | Comment |
|---|---|---|---|
| Walkthrough&nbsp;video | [walkthrough.MOV](https://huggingface.co/datasets/SLAM3R/SLAM3R-V2_Demo/resolve/main/walkthrough.MOV?download=true) | `data/walkthrough.MOV` | Indoor–outdoor walkthrough |
| Walkthrough&nbsp;images | [walkthrough.zip](https://huggingface.co/datasets/SLAM3R/SLAM3R-V2_Demo/resolve/main/walkthrough.zip?download=true) | `data/walkthrough/` | Frames from the walkthrough video |
| Office&nbsp;images | [office.zip](https://huggingface.co/datasets/SLAM3R/SLAM3R-V2_Demo/resolve/main/office.zip?download=true) | `data/office/` | Office walkthrough |

Download the inputs for the demo you want to run:

```bash
mkdir -p data/walkthrough data/office

# SLAM demo: video input
hf download SLAM3R/SLAM3R-V2_Demo walkthrough.MOV \
  --type dataset --local-dir data

# SLAM demo: image input
hf download SLAM3R/SLAM3R-V2_Demo walkthrough.zip \
  --type dataset --local-dir data
unzip -j data/walkthrough.zip '*.jpg' -d data/walkthrough

# Replay demo: office images
hf download SLAM3R/SLAM3R-V2_Demo office.zip \
  --type dataset --local-dir data
unzip -j data/office.zip '*.jpg' -d data/office
```

### SLAM Demo

Reconstruct the walkthrough images with DA3 Giant (default):

```bash
bash scripts/infer.sh --config configs/pipeline_demo.yaml
```

Results are saved to `outputs/walkthrough_da3/`. To use VGGT-Omega:

```bash
bash scripts/infer.sh --model configs/vggt_omega.yaml \
  --config configs/pipeline_demo.yaml --output outputs/walkthrough_omega
```

To take the walkthrough video as input directly:

```bash
bash scripts/infer.sh --input data/walkthrough.MOV \
  --config configs/pipeline_demo.yaml --output outputs/walkthrough_video
```

Each run saves `reconstruction.ply`, `c2w.npy`, and `intrinsics.npy` in its output directory.

### Replay Demo

Reconstruct the office images and record replay snapshots:

```bash
bash scripts/infer.sh --input data/office --output outputs/office --save_replay
```

Render the recording to a video:

```bash
bash scripts/render_video.sh --root outputs/office --output outputs/office/global.mp4
```

`--root` is the inference output directory; snapshots are read from its `replay/` subdirectory. See the comments in [configs/view.json](configs/view.json) to select Global or Chase view and adjust playback speed.

Here we show the generated Global view (left) and Chase view (right), played at 3× speed:

![Office replay: Global and Chase views](media/replay_demo.gif)

### Your Own Data

Use `--input` to select an image directory or video file and `--output` to choose a new run directory. Images are read in filename order; the scripts default to JPEG images, and PNG images can be selected with `--pattern "*.png"`.

Default reconstruction settings are defined in [configs/pipeline.yaml](configs/pipeline.yaml). Use [configs/pipeline_demo.yaml](configs/pipeline_demo.yaml) as a template for your overrides and pass your YAML file with `--config`. Omitted settings keep their defaults. You can also edit the options in [scripts/infer.sh](scripts/infer.sh) and [scripts/render_video.sh](scripts/render_video.sh).

## Citation

If you find our work helpful in your research, please consider citing:

```bibtex
@inproceedings{liu2025slam3r,
  title={Slam3r: Real-time dense scene reconstruction from monocular rgb videos},
  author={Liu, Yuzheng and Dong, Siyan and Wang, Shuzhe and Yin, Yingda and Yang, Yanchao and Fan, Qingnan and Chen, Baoquan},
  booktitle={2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={16651--16662},
  year={2025},
  organization={IEEE}
}
@misc{liu2026slam3rv2globallyconsistentdense,
      title={SLAM3R-V2: Globally Consistent Dense SLAM from Monocular RGB Videos}, 
      author={Yuzheng Liu and Siyan Dong and Jincheng Han and Yi Ma and Yanchao Yang and Baoquan Chen},
      year={2026},
      eprint={2612.05911},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.05911}, 
}
```

## Acknowledgments

Thanks to these great repositories: [SLAM3R](https://github.com/pku-vcl-3dv/slam3r), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [VGGT-Omega](https://github.com/facebookresearch/vggt-omega), [SALAD](https://github.com/serizba/salad), and many other inspiring works in the community.
