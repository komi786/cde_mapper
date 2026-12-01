# CDE-Mapper: the published article

This page is about the article and how its results were produced. To map a data dictionary, see
[README.md](README.md).

> K. Gilani, M. Verket, C. Peters, M. Dumontier, H.-P. Brunner-La Rocca, V. Urovi.
> CDE-Mapper: Using retrieval-augmented language models for linking clinical data elements to controlled
> vocabularies. *Computers in Biology and Medicine* 196 (2025) 110745.
> https://doi.org/10.1016/j.compbiomed.2025.110745

```bibtex
@article{gilani2025cdemapper,
  title   = {CDE-Mapper: Using retrieval-augmented language models for linking clinical data elements to controlled vocabularies},
  author  = {Gilani, Komal and Verket, Marlo and Peters, Christof and Dumontier, Michel and Brunner-La Rocca, Hans-Peter and Urovi, Visara},
  journal = {Computers in Biology and Medicine},
  volume  = {196},
  pages   = {110745},
  year    = {2025},
  doi     = {10.1016/j.compbiomed.2025.110745}
}
```

## Reproducing the published results

The code in this repository has been developed further since the article. The results in the article were
produced with the code snapshot of October 2024:

- **Code and results archive:** Zenodo, https://zenodo.org/records/24732470 (code snapshot, few-shot
  examples, evaluation script, package versions, the HF Studies benchmark created for the article, and the
  model outputs and scores for NCBI-DC, BC5CDR-D and HF Studies).
- **Vocabularies:** OMOP vocabularies are not redistributed; download them from
  [Athena](https://athena.ohdsi.org).

Scores are computed with the archived evaluation script (accuracy@k over the stored top-10 candidates per
query).

### Re-scored values

Re-scoring the archived outputs gives the values below where they differ from the article (Acc@1, Acc@3).
Conclusions are unchanged: reranking improves Acc@1 for every model and dataset.

| Table | Model | Dataset | Article | Re-scored |
|---|---|---|---|---|
| 3 | CDE-Mapper (Llama3.1) | BC5CDR-D | 88.2 | 88.1 |
| 7 | Llama3.1, step 1 | HF Studies | 85.4, 89.0 | 85.4, 91.7 |
| 7 | Llama3.1, step 1 | NCBI-DC | 94.2, 96.4 | 94.2, 96.9 |
| 7 | GPT4o-mini, step 1 | NCBI-DC | 92.8, 96.4 | 92.8, 96.9 |
| 7 | GPT4o-mini, step 2 | NCBI-DC | 93.3, 96.9 | 93.3, 96.4 |
| 7 | GPT4o-mini, step 1 | MIID | 70.8, 75.4 | 65.5, 75.4 |
| 7 | GPT4o-mini, step 2 | BC5CDR-D | 88.6, 90.3 | 88.6, 92.6 |
| 7 | GPT4, step 1 | HF Studies | 81.4, 90.2 | 81.7, 90.2 |
| 7 | GPT4, step 2 | HF Studies | 83.2, 91.7 | 83.2, 90.2 |
| 7 | GPT4, step 2 | BC5CDR-D | 88.3, 92.6 | 88.3, 91.9 |

Section 5.2.4: on HF Studies, Llama3.1 improved from 85.4% to 86.4% and GPT4o-mini from 84.5% to 85.2%.
