# Attribution

The planner in `web/models/smollm2-scene-v4-fast/` was trained on scene graphs that an OpenAI model wrote for text prompts from the datasets below. The prompts themselves are not redistributed, except the 30 test scenes in `web/pixel-scene/aesthetics_grid_scenes.json` and the example prompts in `training/*.md`, which come from these datasets.

## Datasets

| Dataset | Prompts used | License | Source |
|---|---|---|---|
| Pick-a-Pic v2 | 5,850 | MIT | Kirstain et al. We used the community deduplicated prompt copy [`AlekseyKorshuk/pickapic_v2-prompts-dedup`](https://huggingface.co/datasets/AlekseyKorshuk/pickapic_v2-prompts-dedup) of [`yuvalkirstain/pickapic_v2`](https://huggingface.co/datasets/yuvalkirstain/pickapic_v2). |
| COCO Captions 2017 | 2,253 | CC BY 4.0 | [cocodataset.org](https://cocodataset.org/#termsofuse) |
| Localized Narratives (COCO val) | 1,692 | CC BY 4.0 | [google.github.io/localized-narratives](https://google.github.io/localized-narratives/) |
| T2I-CompBench | 531 | MIT | [github.com/Karine-Huang/T2I-CompBench](https://github.com/Karine-Huang/T2I-CompBench) |
| PartiPrompts | 515 | Apache-2.0 | [google-research/parti](https://github.com/google-research/parti), via [`nateraw/parti-prompts`](https://huggingface.co/datasets/nateraw/parti-prompts) |
| DiffusionDB-2M (prompts) | 335 | CC0 1.0 | [poloclub/diffusiondb](https://github.com/poloclub/diffusiondb) |
| Visual Genome (relationships) | 324 | CC BY 4.0 | [visualgenome.org](https://homes.cs.washington.edu/~ranjay/visualgenome/) |
| Probe prompts | 476 | — | 371 drawn from the datasets above; 105 written for this project. |

### Required attributions (CC BY 4.0)

- **COCO Captions** — annotations © COCO Consortium, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Prompts were selected and labelled; captions unchanged.
- **Localized Narratives** — © Google LLC, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Narratives were selected and labelled; text unchanged.
- **Visual Genome** — "Visual Genome by Ranjay Krishna et al.", licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Relationship triples were turned into short prompts.

## Models

| Model | Use | License |
|---|---|---|
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | Base of the planner (weights in this repo are a derivative) | Apache-2.0 |
| [AnticPan/mini-pixel-art](https://huggingface.co/AnticPan/mini-pixel-art) (`l-p1`) | Sprite generator, loaded from Hugging Face at runtime | MIT (trained on [Angais/pixel-art-atlas-1.4m](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m), CC0) |
| OpenAI `gpt-6-luna` | Wrote the training scene graphs (labels) | Output used under the [OpenAI terms of use](https://openai.com/policies/terms-of-use/) |

## Citations

```bibtex
@misc{allal2025smollm2,
  title  = {SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model},
  author = {Loubna Ben Allal and others},
  year   = {2025}, eprint = {2502.02737}, archivePrefix = {arXiv}
}
@inproceedings{kirstain2023pickapic,
  title     = {Pick-a-Pic: An Open Dataset of User Preferences for Text-to-Image Generation},
  author    = {Yuval Kirstain and Adam Polyak and Uriel Singer and Shahbuland Matiana and Joe Penna and Omer Levy},
  booktitle = {NeurIPS}, year = {2023}
}
@inproceedings{lin2014coco,
  title     = {Microsoft COCO: Common Objects in Context},
  author    = {Tsung-Yi Lin and others},
  booktitle = {ECCV}, year = {2014}
}
@inproceedings{chen2015cococaptions,
  title  = {Microsoft COCO Captions: Data Collection and Evaluation Server},
  author = {Xinlei Chen and others},
  year   = {2015}, eprint = {1504.00325}, archivePrefix = {arXiv}
}
@inproceedings{pont-tuset2020localized,
  title     = {Connecting Vision and Language with Localized Narratives},
  author    = {Jordi Pont-Tuset and Jasper Uijlings and Soravit Changpinyo and Radu Soricut and Vittorio Ferrari},
  booktitle = {ECCV}, year = {2020}
}
@article{krishna2017visualgenome,
  title   = {Visual Genome: Connecting Language and Vision Using Crowdsourced Dense Image Annotations},
  author  = {Ranjay Krishna and others},
  journal = {International Journal of Computer Vision}, volume = {123}, pages = {32--73}, year = {2017}
}
@inproceedings{huang2023t2icompbench,
  title     = {T2I-CompBench: A Comprehensive Benchmark for Open-world Compositional Text-to-image Generation},
  author    = {Kaiyi Huang and Kaiyue Sun and Enze Xie and Zhenguo Li and Xihui Liu},
  booktitle = {NeurIPS Datasets and Benchmarks}, year = {2023}
}
@article{yu2022parti,
  title   = {Scaling Autoregressive Models for Content-Rich Text-to-Image Generation},
  author  = {Jiahui Yu and others},
  journal = {Transactions on Machine Learning Research}, year = {2022}
}
@inproceedings{wang2023diffusiondb,
  title     = {DiffusionDB: A Large-scale Prompt Gallery Dataset for Text-to-Image Generative Models},
  author    = {Zijie J. Wang and Evan Montoya and David Munechika and Haoyang Yang and Benjamin Hoover and Duen Horng Chau},
  booktitle = {ACL}, year = {2023}
}
```
