# Dataset setup

Datasets are not redistributed by this repository. Obtain them from their
official providers and comply with their licenses.

## LEVIR-MCI

Obtain LEVIR-MCI from the official Change-Agent release:
https://github.com/Chen-Yang-Liu/Change-Agent. The experiments use 6815/1333/
1929 train/validation/test pairs. Stage 1 uses a change-balanced 4000/800
training/validation subset, whereas caption training uses the full splits.

Expected image layout after materialization:

```text
<data-root>/LEVIR-MCI-dataset/
  images/
    train/A/*.png
    train/B/*.png
    val/A/*.png
    val/B/*.png
    test/A/*.png
    test/B/*.png
  label/*.png                 # Stage-1 training masks
```

The Change-Agent metadata directory must provide:

```text
<change-agent-root>/data/LEVIR_MCI/
  train.txt
  val.txt
  test.txt
  tokens/
  vocab.json
```

The release does not alter the official splits, captions, vocabulary, masks,
or change/no-change definition.

## SECOND-CC

Obtain SECOND-CC from the dataset authors' release:
https://github.com/ChangeCapsInRS/SecondCC. The dataset contains 6041 unique
bi-temporal pairs with an original 4219/595/1227 train/validation/test split.
The released augmented indexing used in our experiments doubles the training
and validation entries but leaves the test set unchanged, giving
8438/1190/1227 samples.

The preparation code expects the following extracted layout by default:

```text
<data-root>/SECOND-CC-AUG/
  train/rgb/A/  train/rgb/B/  train/sem/A/  train/sem/B/
  val/rgb/A/    val/rgb/B/    val/sem/A/    val/sem/B/
  test/rgb/A/   test/rgb/B/   test/sem/A/   test/sem/B/
```

## WHU-CDC

Obtain WHU-CDC from its public dataset page:
https://huggingface.co/datasets/hygge10111/RS-CDC. The split used in all
experiments contains 5947/743/744 train/validation/test samples.

The preparation code expects:

```text
<data-root>/WHU_CDC/whu_CDC_dataset/
  images/train/A/  images/train/B/  images/train/label/
  images/val/A/    images/val/B/    images/val/label/
  images/test/A/   images/test/B/   images/test/label/
```

## Cross-dataset protocol

The scripts under `stage8_1_multidataset_full` build dataset-specific views and
metadata. Each experiment uses the target dataset's own training images,
captions, vocabulary, and train/validation/test split. These are
independently supervised reproductions used to assess method-level
reproducibility across datasets. All compared methods use the same split,
caption annotations, vocabulary, and augmentation/indexing configuration for a
given dataset.

Exact metadata-generation, view-construction, configuration, and training
commands are provided in
`experiments/legacy_stages/stage8_1_multidataset_full/README.md`.

Because local extractions may use different folder names, inspect
`runner/prepare_views.py` before materializing and pass the official dataset
roots used on your machine.

## Generated degradations

Degradations are generated online from clean images. The deterministic test
seed is `20260928`; the seed additionally includes degradation type, target
side, image name, and temporal side. Do not commit generated degraded images or
feature caches.
