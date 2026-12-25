# First Glance

**Drop in a design and see where people will probably look first. It runs in your browser.**

[Open the live page](https://rbbtz.github.io/first-glance/)

[![Test and publish](https://github.com/rbbtz/first-glance/actions/workflows/deploy.yml/badge.svg)](https://github.com/rbbtz/first-glance/actions/workflows/deploy.yml)

![A coral and blue eye chart that reads You read this before this, above a poster shown the way an eye takes it in](public/screenshot.png)

## The problem

A designer places a button and hopes people see it. Finding out takes an eye tracking study or weeks of live data. By then the design has shipped.

Tools that predict attention exist, but most are paid services that need you to upload unreleased work.

## What it does

- **Through their eyes:** the design stays sharp where people look and blurs where they do not.
- **Two moments:** compare the first second with the first three.
- **Measure anything:** draw a box around a button or a logo and see what share of looks it gets for its size.
- **A likely order:** five numbered spots show how the eye may travel.
- **Private:** the model runs on your device. Your design is never uploaded.

## How good is it?

I trained it on real eye tracking and kept 108 designs aside. These are its scores on those.

| First three seconds                               | This model | Usual spot | Perfect |
| ------------------------------------------------- | ---------- | ---------- | ------- |
| Its top spot is a place people really looked most | 85%        | 40%        | 100%    |
| Share of real looks inside the tenth it marks     | 51%        | 32%        | 68%     |
| Match with the full map (correlation)             | 0.69       | 0.43       | 1.00    |

"Usual spot" guesses the same average place for every web page, poster, desktop app or phone app. It is a tough rival, because people do tend to look at the top left of a screen.

For the first second alone, the match is 0.57 against 0.41 for the usual spot. It does best on phone apps and worst on desktop apps.

Research models report matches between 0.56 and 0.73 on the same dataset ([Hosseini et al., 2024](https://arxiv.org/html/2406.17815v2)). Their test designs and settings differ from mine, so that is a rough guide and not a ranking.

## Who it is for

- **A product designer** checking a layout before a review.
- **A product manager** settling "nobody will see that button" with more than opinion.
- **A design historian or curator** curious about how a poster leads the eye.

## Decisions worth explaining

- **Blur beats a rainbow.** Heat maps show data about looking. A sharp and blurred picture shows what looking is like.
- **Size matters in the score.** A big banner gets looks because it is big. The page always compares looks with area.
- **Small enough for a phone.** The model is 3.4 MB. The first view needs none of it, because the samples are scored in advance.
- **The misses are on the page.** Each type of design shows a good, a typical and a poor example.

## How the design works

Opticians use an eye chart on a panel that is half red and half green. The headline borrows that chart in coral and blue: each line is smaller and gets read later. Coral then stands for the first second and blue for the first three. Where the model and real eyes overlap, the map turns dark.

The colors come from one set in _A Dictionary of Color Combinations_, which Sanzo Wada began in the 1930s. Every project of mine uses the same set.

## How it works

1. [`tools/train.py`](tools/train.py) trains the network on the UEyes dataset.
2. [`tools/model.py`](tools/model.py) is the network: MobileNetV3 with a small feature pyramid and a learned sense of where people tend to look.
3. [`tools/export.py`](tools/export.py) stores each weight in one byte and measures the result on the held back designs.
4. [`src/worker.ts`](src/worker.ts) runs the model in the browser with ONNX Runtime.
5. [`src/eyes.ts`](src/eyes.ts) turns its two maps into boxes, spots and words.

## How I checked it

- The scores above come from the exact file the page uses, after shrinking.
- A browser test opens a design and confirms the browser's answer matches the Python one to within two points.
- The unit tests recompute the match printed under every example.

## Limits

- People in the study were free to look around. Someone hunting for a price behaves differently.
- It predicts where eyes go, not whether a design is good or clear.
- The order of spots is my estimate from two maps. The study's exact eye paths were not used.
- Very long pages need cropping to about one screen.
- It has not been tested against designers' own eye tracking yet.

## Built with

| Part                            | Tool                                                                 |
| ------------------------------- | -------------------------------------------------------------------- |
| Interface                       | React 19 and TypeScript                                              |
| Training                        | PyTorch                                                              |
| Model in the browser            | ONNX Runtime Web, in a web worker                                    |
| Build                           | Vite 8                                                               |
| Unit tests                      | Vitest                                                               |
| Browser and accessibility tests | Playwright and axe                                                   |
| Code style                      | Biome                                                                |
| Publishing                      | GitHub Actions, which releases the page only after every test passes |

## Run it

Needs Node 22 or later.

```
npm install
npm run dev
```

```
npm run lint
npm test
npm run build
npm run e2e
```

## Credits

- **Eye tracking:** [UEyes](https://zenodo.org/records/8010312) by Yue Jiang and colleagues, 2023, CC BY 4.0. The maps in `src/proof.json` are made from it.
- **Poster:** [May Milton](https://clevelandart.org/art/1952.10) by Henri de Toulouse-Lautrec, 1895. Cleveland Museum of Art, CC0.
- **Starting weights:** MobileNetV3 from the [timm](https://github.com/huggingface/pytorch-image-models) library, Apache License 2.0.

I'm [Rob Betz](https://github.com/rbbtz), a product manager in Brooklyn. More of my projects are on [my GitHub profile](https://github.com/rbbtz). The code is under the MIT License.
