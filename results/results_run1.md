# Evaluation results

2026-12-01 16:36 · classifier `openai/clip-vit-base-patch32` · OCR EasyOCR en+hu · LLM `qwen2.5:7b` (ollama)

## 1. Classifier (CLIP zero-shot)

n = 123 · accuracy **80.5%** · document-vs-other accuracy (the pipeline's stop decision) **86.2%**

### Confusion matrix

|              |   pred receipt |   pred invoice |   pred other |
|:-------------|---------------:|---------------:|-------------:|
| true receipt |             43 |              7 |            0 |
| true invoice |              0 |             24 |            2 |
| true other   |              1 |             14 |           32 |

![confusion matrix](confusion_matrix.png)

### Per class

| class   |   n | precision   | recall   | f1    |
|:--------|----:|:------------|:---------|:------|
| receipt |  50 | 97.7%       | 86.0%    | 91.5% |
| invoice |  26 | 53.3%       | 92.3%    | 67.6% |
| other   |  47 | 94.1%       | 68.1%    | 79.0% |

### Accuracy per source

| source                     |   n | accuracy   |
|:---------------------------|----:|:-----------|
| cord                       |  24 | 100.0%     |
| photo                      |   2 | 100.0%     |
| rvl:advertisement          |   3 | 100.0%     |
| rvl:budget                 |   3 | 0.0%       |
| rvl:email                  |   3 | 100.0%     |
| rvl:file folder            |   3 | 33.3%      |
| rvl:form                   |   3 | 0.0%       |
| rvl:handwritten            |   3 | 66.7%      |
| rvl:invoice                |  25 | 92.0%      |
| rvl:letter                 |   3 | 100.0%     |
| rvl:memo                   |   3 | 66.7%      |
| rvl:news article           |   3 | 100.0%     |
| rvl:presentation           |   3 | 100.0%     |
| rvl:questionnaire          |   3 | 66.7%      |
| rvl:resume                 |   3 | 33.3%      |
| rvl:scientific publication |   3 | 100.0%     |
| rvl:scientific report      |   3 | 100.0%     |
| rvl:specification          |   3 | 33.3%      |
| sroie                      |  25 | 72.0%      |
| synthetic                  |   2 | 100.0%     |

## 2. OCR (EasyOCR + preprocessing)

CER = character error rate (edit distance / reference length) against the dataset's text, both grouped into lines in reading order. `cer_bag` aligns tokens regardless of order (reading-order differences are free, split or merged tokens cost more).

| source    |   n |   ocr_conf | cer   | cer_median   | cer_bag   |
|:----------|----:|-----------:|:------|:-------------|:----------|
| cord      |  47 |       0.64 | 20.2% | 17.1%        | 34.0%     |
| sroie     |  50 |       0.71 | 18.2% | 17.8%        | 28.4%     |
| synthetic |   2 |       0.93 | –     | –            | –         |

## 3. Extraction – per-field exact match

Normalized exact match (vendor: case/accents/punctuation ignored; amounts ±0.01; items: the multiset of line prices). `vendor_fuzzy` and `items_f1` are partial-credit scores. `key_fields_correct` = every labelled field among date, items, total, vat is correct.

| source    | field              |   n | without retry   | with validation + retry   | end-to-end (with classifier stop)   |
|:----------|:-------------------|----:|:----------------|:--------------------------|:------------------------------------|
| cord      | total              |  47 | 70.2%           | 76.6%                     | 76.6%                               |
| cord      | vat                |  47 | 70.2%           | 72.3%                     | 72.3%                               |
| cord      | items              |  47 | 34.0%           | 48.9%                     | 48.9%                               |
| cord      | items_f1           |  47 | 48.1%           | 63.8%                     | 63.8%                               |
| cord      | key_fields_correct |  47 | 29.8%           | 40.4%                     | 40.4%                               |
| sroie     | vendor             |  50 | 50.0%           | 50.0%                     | 50.0%                               |
| sroie     | vendor_fuzzy       |  50 | 78.1%           | 79.3%                     | 79.3%                               |
| sroie     | date               |  50 | 82.0%           | 76.0%                     | 76.0%                               |
| sroie     | total              |  50 | 78.0%           | 72.0%                     | 72.0%                               |
| sroie     | key_fields_correct |  50 | 66.0%           | 60.0%                     | 60.0%                               |
| synthetic | vendor             |   2 | 100.0%          | 100.0%                    | 100.0%                              |
| synthetic | vendor_fuzzy       |   2 | 100.0%          | 100.0%                    | 100.0%                              |
| synthetic | date               |   2 | 100.0%          | 100.0%                    | 100.0%                              |
| synthetic | total              |   2 | 100.0%          | 100.0%                    | 100.0%                              |
| synthetic | vat                |   2 | 100.0%          | 100.0%                    | 100.0%                              |
| synthetic | items              |   2 | 100.0%          | 100.0%                    | 100.0%                              |
| synthetic | items_f1           |   2 | 100.0%          | 100.0%                    | 100.0%                              |
| synthetic | key_fields_correct |   2 | 100.0%          | 100.0%                    | 100.0%                              |

## 4. Validation

A first answer is *wrong* if any labelled key field (date, items, total, vat) differs from the ground truth. *Flagged* = validation found at least one error. SROIE labels only date and total, so a correct flag about wrong items counts as a false alarm there; CORD (items, total, vat) is the fairer measure.

| source    |   n |   first answer wrong | catch rate (flagged | wrong)   | false alarms (flagged | correct)   | flag precision (wrong | flagged)   |
|:----------|----:|---------------------:|:-------------------------------|:-----------------------------------|:-----------------------------------|
| cord      |  47 |                   33 | 90.9%                          | 7.1%                               | 96.8%                              |
| sroie     |  50 |                   17 | 76.5%                          | 60.6%                              | 39.4%                              |
| synthetic |   2 |                    0 | –                              | 0.0%                               | –                                  |
| all       |  99 |                   50 | 86.0%                          | 42.9%                              | 67.2%                              |

## 5. Self-correction retry

|   retried | validator satisfied after retry   |   retry answer used | wrong → correct (ground truth)   |   correct → wrong (harm) |
|----------:|:----------------------------------|--------------------:|:---------------------------------|-------------------------:|
|        64 | 14 (21.9%)                        |                  29 | 5 / 43                           |                        3 |

## 6. End-to-end

| stage                             |   n | documents fully correct   |
|:----------------------------------|----:|:--------------------------|
| without retry                     |  99 | 49.5%                     |
| with validation + retry           |  99 | 51.5%                     |
| end-to-end (with classifier stop) |  99 | 51.5%                     |

## Validation errors raised (first answers)

| check               |   count |
|:--------------------|--------:|
| sum_mismatch        |      47 |
| thousands_separator |      20 |
| line_mismatch       |      19 |
| not_in_ocr          |      18 |
| vat_implausible     |       6 |
| qty_line_item       |       5 |
| no_items            |       3 |
| missing_total       |       1 |

## Timing per document

| ocr_s   | extract_s   | total_s   |
|:--------|:------------|:----------|
| 0.75 s  | 6.60 s      | 12.16 s   |

## OCR preprocessing ablation

39 images, mean CER (lower is better)

| clahe   | deskew   | cer cord   | cer sroie   |   confidence cord |   confidence sroie |
|:--------|:---------|:-----------|:------------|------------------:|-------------------:|
| False   | False    | 27.7%      | 19.9%       |              0.57 |               0.71 |
| False   | True     | 29.7%      | 19.8%       |              0.55 |               0.71 |
| True    | False    | 23.1%      | 19.0%       |              0.61 |               0.72 |
| True    | True     | 25.4%      | 19.0%       |              0.6  |               0.72 |
