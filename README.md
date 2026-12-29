# Was this anime art made by AI?

[![CI](https://github.com/youuiiiii/thesis-anime-ai-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/youuiiiii/thesis-anime-ai-detector/actions/workflows/ci.yml)

The demo for my undergraduate thesis at Universitas Multimedia Nusantara. It looks at an anime illustration and guesses whether a person or an AI made it.

![The demo with an example image and the model's guess](docs/demo.png)

## The question

AI image generators can leave traces that are hard to see but show up in the frequencies of an image. I tested whether a ResNet-18 gets better when it sees those frequencies next to the normal picture.

## The answer

A little, but not much. Average over three training runs, on 20,445 test images:

| What the model sees | Accuracy | Macro F1 | Accuracy per run |
|---|---:|---:|---|
| Picture only | 97.58% | 0.9666 | 97.42, 97.76, 97.56 |
| Picture + FFT per color | 97.63% | 0.9672 | 97.54, 97.58, 97.76 |
| **Picture + DCT per color** | **97.75%** | **0.9686** | 97.45, 97.98, 97.83 |

The gain is about as large as the difference between two runs of the same model. The grayscale versions had one run each and did not beat the picture alone by a clear margin (DCT 97.43%, FFT 97.35%).

The demo uses the best run of each model, so it shows slightly higher numbers.

## How it works

```mermaid
flowchart LR
    A[Illustration] --> B[Shrink to 224 x 224]
    B --> C[ResNet-18]
    B --> D[DCT or FFT map, 64 x 64]
    D --> E[Small CNN]
    C --> F[Combine]
    E --> F
    F --> G[AI or person]
```

- **Data:** 135,262 images from AnimeDL-2M after removing near-duplicates with perceptual hashing, split about 70/15/15.
- **Training code:** in a separate private repository. I am happy to share it on request.
- **Thesis:** [in the UMN repository](https://kc.umn.ac.id/id/eprint/47504/), in Indonesian.

## Run it

You need Python 3.11 or newer. The models are included, so cloning takes about 230 MB.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limits

- It is wrong for about 1 in 40 images from its own dataset. Expect more mistakes with new AI tools, other art styles, screenshots and heavily compressed images.
- It gives a guess, not proof. Please do not use it to accuse an artist.
- In December 2026 I fixed a difference between the demo and the training code: they shrank images in different ways. On 1,200 test images this changed about 1% of the guesses.

The example image is AI-generated and comes from the test set.
